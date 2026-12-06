"""Chunked Liger-style autograd engine for sparse residual-bucketed distillation loss.

Never materializes the full [N, V] logits tensor: projects hidden states in bounded
chunks [C, V], runs Steps A-F forward + in-place dZ_c (via Triton on CUDA or exact
vectorized PyTorch on CPU/MPS), and immediately accumulates dH and FP32 dW.
"""

from __future__ import annotations

from typing import Optional

import torch

from kiln.config import KilnConfig
from kiln.format.slab import KilnSparseBatch
from kiln.loss.triton_sparse_kl import HAS_TRITON, launch_triton_sparse_kl_chunk
from kiln.types import Backend, Divergence, WireFormat
from kiln.utils.numerics import logaddexp_safe


def _pytorch_steps_a_to_f_chunk(
    z_chunk: torch.Tensor,              # [C, V], overwritten in-place with dZ_chunk
    row_offsets_chunk: torch.Tensor,    # int32[C + 1]
    residuals_chunk: torch.Tensor,      # fp32[C]
    tok_ids_all: torch.Tensor,          # int32[M]
    probs_all_fp32: torch.Tensor,       # fp32[M]
    divergence: Divergence,
    temperature: float,
    norm_scale: float,
    jsd_lambda: float,
    residual_eps: float,
    ce_alpha: float,
    labels_chunk: Optional[torch.Tensor],
) -> torch.Tensor:
    """Vectorized PyTorch implementation of Steps A-F (runs on CPU, MPS, and CUDA).

    Uses the exact same -inf sparse masking and division-free Forward KL gradient math
    as the Triton kernel so CPU/MPS behavior matches CUDA Triton bit-for-bit up to FP tol.
    """
    c, v = z_chunk.shape
    device = z_chunk.device
    orig_dtype = z_chunk.dtype
    inv_t = 1.0 / temperature
    t_sq = temperature * temperature

    # Work in FP32 (or FP64 if input is FP64 for gradcheck!)
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    u_work = z_chunk.to(work_dtype)

    # Extract flat slice of entries belonging to this chunk
    chunk_start = int(row_offsets_chunk[0].item())
    chunk_end = int(row_offsets_chunk[-1].item())
    lengths = (row_offsets_chunk[1:] - row_offsets_chunk[:-1]).to(torch.long)
    row_ids = torch.repeat_interleave(
        torch.arange(c, device=device, dtype=torch.long), lengths
    )
    ids_c = tok_ids_all[chunk_start:chunk_end].to(torch.long)
    p_c = probs_all_fp32[chunk_start:chunk_end].to(work_dtype)
    r_c = residuals_chunk.to(work_dtype)

    # Step A: gather sparse support logits before masking
    u_s = u_work[row_ids, ids_c]
    z_s = u_s * inv_t

    # Optional CE: capture raw label logits before masking
    has_ce = ce_alpha > 0.0 and labels_chunk is not None
    need_temp_ce = has_ce and abs(temperature - 1.0) > 1e-6
    if has_ce:
        assert labels_chunk is not None
        labels_c = labels_chunk.to(torch.long)
        ce_active = labels_c >= 0
        safe_labels = labels_c.clamp(min=0)
        u_label = u_work[torch.arange(c, device=device), safe_labels]
    else:
        ce_active = torch.zeros(c, dtype=torch.bool, device=device)
        safe_labels = torch.zeros(c, dtype=torch.long, device=device)
        u_label = torch.zeros(c, dtype=work_dtype, device=device)

    # Segmented logsumexp over S_i per row
    if ids_c.numel() > 0:
        max_s = torch.full((c,), float("-inf"), dtype=work_dtype, device=device)
        max_s.scatter_reduce_(0, row_ids, z_s, reduce="amax", include_self=True)
        exp_s = torch.exp(z_s - max_s[row_ids])
        sum_exp_s = torch.zeros(c, dtype=work_dtype, device=device)
        sum_exp_s.scatter_add_(0, row_ids, exp_s)
        l_s = torch.where(lengths > 0, max_s + torch.log(sum_exp_s.clamp(min=1e-300)), torch.full((c,), float("-inf"), dtype=work_dtype, device=device))

        if need_temp_ce:
            max_u_s = torch.full((c,), float("-inf"), dtype=work_dtype, device=device)
            max_u_s.scatter_reduce_(0, row_ids, u_s, reduce="amax", include_self=True)
            sum_u_s = torch.zeros(c, dtype=work_dtype, device=device)
            sum_u_s.scatter_add_(0, row_ids, torch.exp(u_s - max_u_s[row_ids]))
            l_ce_s = torch.where(lengths > 0, max_u_s + torch.log(sum_u_s.clamp(min=1e-300)), torch.full((c,), float("-inf"), dtype=work_dtype, device=device))
        else:
            l_ce_s = l_s
    else:
        l_s = torch.full((c,), float("-inf"), dtype=work_dtype, device=device)
        l_ce_s = l_s

    # Step B: in-place sparse mask with -inf on u_work
    u_work[row_ids, ids_c] = float("-inf")

    # Step C: exact L_res = logsumexp_{v not in S_i}(z)
    z_masked = u_work * inv_t
    l_res = torch.logsumexp(z_masked, dim=-1)
    l_full = logaddexp_safe(l_s, l_res)
    log_q_res = l_res - l_full
    q_res = torch.where(torch.isneginf(l_res), torch.zeros_like(l_res), torch.exp(log_q_res))

    log_q_s = z_s - l_full[row_ids]
    q_s = torch.exp(log_q_s)

    # Step D: exact row losses & gradient terms
    kd_weight = 1.0 - ce_alpha
    kd_grad_scale = norm_scale * kd_weight * temperature

    if divergence is Divergence.FORWARD_KL:
        p_pos = p_c > 0.0
        log_p_c = torch.where(p_pos, torch.log(p_c.clamp(min=1e-300)), torch.zeros_like(p_c))
        term_s = torch.zeros(c, dtype=work_dtype, device=device)
        term_s.scatter_add_(0, row_ids, torch.where(p_pos, p_c * (log_p_c - log_q_s), torch.zeros_like(p_c)))
        r_pos = r_c > 0.0
        term_r = torch.where(r_pos, r_c * (torch.log(r_c.clamp(min=1e-300)) - log_q_res), torch.zeros_like(r_c))
        kd_losses = t_sq * (term_s + term_r)

        # Step E (Forward KL — division-free!)
        q_tail = torch.exp(z_masked - l_full[:, None])
        q_cond = torch.where(
            torch.isneginf(l_res)[:, None],
            torch.zeros_like(z_masked),
            torch.exp(z_masked - l_res[:, None]),
        )
        dz = kd_grad_scale * (q_tail - r_c[:, None] * q_cond)
        grad_s = kd_grad_scale * (q_s - p_c)

    elif divergence is Divergence.REVERSE_KL:
        p_safe = p_c.clamp(min=residual_eps)
        r_safe = r_c.clamp(min=residual_eps)
        g_s = log_q_s - torch.log(p_safe)
        g_res = torch.where(torch.isneginf(l_res), torch.zeros_like(l_res), log_q_res - torch.log(r_safe))
        g_bar = torch.zeros(c, dtype=work_dtype, device=device)
        g_bar.scatter_add_(0, row_ids, q_s * g_s)
        g_bar = g_bar + q_res * g_res
        kd_losses = t_sq * g_bar

        q_tail = torch.exp(z_masked - l_full[:, None])
        dz = (kd_grad_scale * (g_res - g_bar))[:, None] * q_tail
        grad_s = kd_grad_scale * q_s * (g_s - g_bar[row_ids])

    elif divergence is Divergence.JSD:
        lam = jsd_lambda
        one_m_lam = 1.0 - lam
        log_lam = torch.log(torch.tensor(lam, dtype=work_dtype, device=device))
        log_1ml = torch.log(torch.tensor(one_m_lam, dtype=work_dtype, device=device))

        p_pos = p_c > 0.0
        log_p_c = torch.where(p_pos, torch.log(p_c.clamp(min=1e-300)), torch.full_like(p_c, float("-inf")))
        log_m_s = logaddexp_safe(log_lam + log_p_c, log_1ml + log_q_s)

        kl_pm_s = torch.zeros(c, dtype=work_dtype, device=device)
        kl_pm_s.scatter_add_(0, row_ids, torch.where(p_pos, p_c * (log_p_c - log_m_s), torch.zeros_like(p_c)))
        kl_qm_s = torch.zeros(c, dtype=work_dtype, device=device)
        kl_qm_s.scatter_add_(0, row_ids, q_s * (log_q_s - log_m_s))

        r_pos = r_c > 0.0
        log_r = torch.where(r_pos, torch.log(r_c.clamp(min=1e-300)), torch.full_like(r_c, float("-inf")))
        log_m_r = logaddexp_safe(log_lam + log_r, log_1ml + log_q_res)
        kl_pm_r = torch.where(r_pos, r_c * (log_r - log_m_r), torch.zeros_like(r_c))
        kl_qm_r = q_res * (log_q_res - log_m_r)

        kd_losses = t_sq * (lam * (kl_pm_s + kl_pm_r) + one_m_lam * (kl_qm_s + kl_qm_r))
        h_s = one_m_lam * (log_q_s - log_m_s)
        h_res = torch.where(torch.isneginf(l_res), torch.zeros_like(l_res), one_m_lam * (log_q_res - log_m_r))
        h_bar = one_m_lam * (kl_qm_s + kl_qm_r)

        q_tail = torch.exp(z_masked - l_full[:, None])
        dz = (kd_grad_scale * (h_res - h_bar))[:, None] * q_tail
        grad_s = kd_grad_scale * q_s * (h_s - h_bar[row_ids])
    else:
        raise ValueError(f"Unsupported divergence: {divergence}")

    total_losses = kd_weight * kd_losses

    # Optional fused hard-label CE
    if has_ce:
        if need_temp_ce:
            l_ce_res = torch.logsumexp(u_work, dim=-1)
            l_ce_full = logaddexp_safe(l_ce_s, l_ce_res)
        else:
            l_ce_full = l_full

        ce_losses = torch.where(ce_active, l_ce_full - u_label, torch.zeros_like(u_label))
        total_losses = total_losses + ce_alpha * ce_losses

        ce_scale = torch.where(ce_active, torch.full((c,), norm_scale * ce_alpha, dtype=work_dtype, device=device), torch.zeros(c, dtype=work_dtype, device=device))
        dz = dz + ce_scale[:, None] * torch.exp(u_work - l_ce_full[:, None])
        grad_s = grad_s + ce_scale[row_ids] * torch.exp(u_s - l_ce_full[row_ids])

    # Step F: scatter sparse support gradients
    dz[row_ids, ids_c] = grad_s

    if has_ce and ce_active.any():
        active_rows = torch.nonzero(ce_active, as_tuple=False).squeeze(-1)
        dz[active_rows, safe_labels[active_rows]] -= norm_scale * ce_alpha

    z_chunk.copy_(dz.to(orig_dtype))
    return total_losses


class KilnSparseKLFunction(torch.autograd.Function):
    """Memory-optimal chunked linear + sparse KL forward/backward autograd function."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        sparse_batch: KilnSparseBatch,
        divergence: Divergence,
        jsd_lambda: float,
        temperature: float,
        ce_alpha: float,
        labels: Optional[torch.Tensor],
        residual_eps: float,
        reduction: str,
        chunk_tokens: int,
        use_triton: bool,
    ) -> torch.Tensor:
        if hidden.ndim != 2:
            raise ValueError(f"Expected 2D hidden [N, D], got {tuple(hidden.shape)}")
        n, d = hidden.shape
        v, d_w = weight.shape
        if d != d_w:
            raise ValueError(f"Hidden dim {d} != lm_head weight dim {d_w}")
        if n != sparse_batch.num_tokens:
            raise ValueError(
                f"Hidden token count {n} != sparse_batch.num_tokens {sparse_batch.num_tokens}"
            )
        if sparse_batch.vocab_size != v:
            raise ValueError(
                f"Weight vocab {v} != sparse_batch.vocab_size {sparse_batch.vocab_size}"
            )

        if n == 0:
            ctx.save_for_backward(
                torch.empty_like(hidden),
                torch.zeros_like(weight) if weight.requires_grad else None,
                torch.zeros_like(bias) if (bias is not None and bias.requires_grad) else None,
            )
            return hidden.new_zeros((), dtype=torch.float32)

        if reduction == "mean":
            norm_scale = 1.0 / float(n)
        elif reduction == "sum":
            norm_scale = 1.0
        else:
            raise ValueError(f"Chunked autograd supports reduction 'mean'|'sum', got {reduction}")

        device = hidden.device
        h_dtype = hidden.dtype
        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = bias is not None and ctx.needs_input_grad[2]

        # Pre-allocate gradient buffers & ONE reusable [C, V] chunk logit buffer
        c_max = min(n, max(1, chunk_tokens))
        z_buf = torch.empty((c_max, v), dtype=h_dtype, device=device)

        d_hidden = torch.empty_like(hidden) if need_dh else None
        acc_dtype = torch.float64 if h_dtype == torch.float64 else torch.float32
        d_weight_acc = torch.zeros((v, d), dtype=acc_dtype, device=device) if need_dw else None
        d_bias_acc = torch.zeros((v,), dtype=acc_dtype, device=device) if need_db else None

        # Ensure sparse batch lives on the same device
        sb = sparse_batch if sparse_batch.device == device else sparse_batch.to(device)
        row_offsets = sb.row_offsets
        residuals = sb.residual_mass

        if use_triton:
            payload_a = sb.packed_u32 if sb.wire_format is WireFormat.V2_PACKED_U32 else sb.token_ids
            payload_b = sb.probs
            k_max_hint = sb.header.k_max_actual
            if k_max_hint <= 0:
                k_max_hint = int((row_offsets[1:] - row_offsets[:-1]).max().item())
            tok_ids_all = probs_all_fp32 = None
        else:
            tok_ids_all, probs_all_fp32 = sb.decode_v1_views()
            payload_a = payload_b = None
            k_max_hint = 0

        w_contig = weight.to(h_dtype)
        b_contig = bias.to(h_dtype) if bias is not None else None
        total_loss = torch.zeros((), dtype=acc_dtype, device=device)

        for i0 in range(0, n, c_max):
            i1 = min(n, i0 + c_max)
            c_len = i1 - i0
            h_c = hidden[i0:i1]
            z_c = z_buf[:c_len]

            # 1. Chunked LM-head projection [C, D] @ [D, V] -> [C, V]
            torch.matmul(h_c, w_contig.T, out=z_c)
            if b_contig is not None:
                z_c.add_(b_contig)

            lbl_c = labels[i0:i1] if labels is not None else None

            # 2. Fused Steps A-F forward + in-place dZ_c overwrite
            if use_triton:
                assert payload_a is not None
                chunk_losses = launch_triton_sparse_kl_chunk(
                    z_chunk=z_c,
                    row_offsets_chunk=row_offsets[i0 : i1 + 1],
                    residuals_chunk=residuals[i0:i1],
                    payload_a=payload_a,
                    payload_b=payload_b,
                    wire_format=sb.wire_format,
                    divergence=divergence,
                    temperature=temperature,
                    norm_scale=norm_scale,
                    jsd_lambda=jsd_lambda,
                    residual_eps=residual_eps,
                    ce_alpha=ce_alpha,
                    labels_chunk=lbl_c,
                    k_max_hint=k_max_hint,
                )
            else:
                assert tok_ids_all is not None and probs_all_fp32 is not None
                chunk_losses = _pytorch_steps_a_to_f_chunk(
                    z_chunk=z_c,
                    row_offsets_chunk=row_offsets[i0 : i1 + 1],
                    residuals_chunk=residuals[i0:i1],
                    tok_ids_all=tok_ids_all,
                    probs_all_fp32=probs_all_fp32,
                    divergence=divergence,
                    temperature=temperature,
                    norm_scale=norm_scale,
                    jsd_lambda=jsd_lambda,
                    residual_eps=residual_eps,
                    ce_alpha=ce_alpha,
                    labels_chunk=lbl_c,
                )

            total_loss = total_loss + chunk_losses.to(acc_dtype).sum()

            # 3. Immediate LM-head backward while z_c (= dZ_c) is hot in memory
            if need_dh:
                assert d_hidden is not None
                torch.matmul(z_c, w_contig, out=d_hidden[i0:i1])
            if need_dw:
                assert d_weight_acc is not None
                # Accumulate in FP32/FP64 to prevent BF16 underflow across many chunks
                d_weight_acc.add_(torch.matmul(z_c.T, h_c).to(acc_dtype))
            if need_db:
                assert d_bias_acc is not None
                d_bias_acc.add_(z_c.to(acc_dtype).sum(dim=0))

        d_weight = d_weight_acc.to(weight.dtype) if d_weight_acc is not None else None
        d_bias = d_bias_acc.to(bias.dtype) if (d_bias_acc is not None and bias is not None) else None

        ctx.save_for_backward(d_hidden, d_weight, d_bias)
        return total_loss * norm_scale

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        d_hidden, d_weight, d_bias = ctx.saved_tensors
        # Fast path: standard scalar loss.backward() has grad_output == 1.0
        if grad_output.ndim == 0 and grad_output.item() == 1.0:
            return (
                d_hidden,
                d_weight,
                d_bias,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        g = grad_output
        return (
            d_hidden * g.to(d_hidden.dtype) if d_hidden is not None else None,
            d_weight * g.to(d_weight.dtype) if d_weight is not None else None,
            d_bias * g.to(d_bias.dtype) if d_bias is not None else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def resolve_use_triton(hidden: torch.Tensor, backend: Backend) -> bool:
    if backend is Backend.PYTORCH:
        return False
    if backend is Backend.TRITON:
        if not (hidden.is_cuda and HAS_TRITON):
            raise RuntimeError(
                f"backend='triton' requested, but is_cuda={hidden.is_cuda}, HAS_TRITON={HAS_TRITON}"
            )
        return True
    # AUTO: use Triton on CUDA when available and not FP64 (gradcheck uses FP64)
    return hidden.is_cuda and HAS_TRITON and hidden.dtype != torch.float64
