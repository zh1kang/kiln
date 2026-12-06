"""Fused Steps A-F Triton kernel for chunked variable-length sparse KL distillation.

Computes exact coarsened Forward KL, Reverse KL, or Generalized JSD (+ optional fused CE)
AND overwrites the chunk logits buffer Z_c [C, V] in-place with dL/dZ_c in two coalesced
vocab passes — zero lookup tables, zero catastrophic cancellation, and division-free
Forward KL gradients unconditionally bounded in [-T, T].
"""

from __future__ import annotations

from typing import Optional

import torch

from kiln.types import Divergence, WireFormat

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False
    triton = None
    tl = None


if HAS_TRITON:

    @triton.jit
    def _decode_u14_triton(u14_i32):
        exp_u5 = (u14_i32 >> 9) & 0x1F
        mant_u9 = u14_i32 & 0x1FF
        fp32_bits = tl.where(exp_u5 == 0, 0, ((exp_u5 + 96) << 23) | (mant_u9 << 14))
        return fp32_bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _logaddexp_scalar(a, b):
        m = tl.maximum(a, b)
        diff = -tl.abs(a - b)
        # If both are -inf, m is -inf and diff is NaN -> guard via m == -inf
        return tl.where(m == float("-inf"), float("-inf"), m + tl.log(1.0 + tl.exp(diff)))

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_V": 2048}, num_warps=4),
            triton.Config({"BLOCK_V": 4096}, num_warps=8),
            triton.Config({"BLOCK_V": 8192}, num_warps=8),
            triton.Config({"BLOCK_V": 8192}, num_warps=16),
        ],
        key=["V", "DIV_MODE", "IS_PACKED_U32", "HAS_CE"],
        restore_value=["Z_ptr"],
    )
    @triton.jit
    def _sparse_kl_fwd_bwd_kernel(
        Z_ptr,               # [C, V] bf16/fp16/fp32 (input raw logits u, overwritten in-place with dZ)
        stride_z_row,
        row_offsets_ptr,     # int32[C + 1] (global offsets into payload arrays)
        residuals_ptr,       # fp32[C]
        payload_a_ptr,       # int32[M] (token_ids in V1, packed_u32 in V2)
        payload_b_ptr,       # fp16[M]  (probs in V1, unused in V2)
        labels_ptr,          # int64[C] (only read if HAS_CE)
        loss_out_ptr,        # fp32[C]
        V,                   # vocab size
        inv_T,               # fp32: 1 / T
        T_val,               # fp32: T
        T_sq,                # fp32: T * T
        norm_scale,          # fp32: 1/N (mean) or 1.0 (sum)
        kd_weight,           # fp32: (1 - ce_alpha)
        ce_weight,           # fp32: ce_alpha
        jsd_lam,             # fp32: lambda for JSD
        res_eps,             # fp32: floor for Reverse KL
        K_CAP: tl.constexpr,          # power-of-2 >= k_max_actual (e.g., 64, 128, 256, 512)
        BLOCK_V: tl.constexpr,
        DIV_MODE: tl.constexpr,       # 0 = FWD_KL, 1 = REV_KL, 2 = JSD
        IS_PACKED_U32: tl.constexpr,
        HAS_CE: tl.constexpr,
        NEED_TEMP_CE: tl.constexpr,   # True when HAS_CE and T != 1.0
    ):
        row = tl.program_id(0)
        z_row_ptr = Z_ptr + row * stride_z_row

        start = tl.load(row_offsets_ptr + row)
        end = tl.load(row_offsets_ptr + row + 1)
        k_i = end - start
        r_i = tl.load(residuals_ptr + row).to(tl.float32)

        # ------------------------------------------------------------------
        # Step A: Gather sparse support (k_i <= K_CAP) into registers
        # ------------------------------------------------------------------
        k_offs = tl.arange(0, K_CAP)
        k_mask = k_offs < k_i
        idx_safe = start + tl.where(k_mask, k_offs, 0)

        if IS_PACKED_U32:
            raw_packed = tl.load(payload_a_ptr + idx_safe, mask=k_mask, other=0)
            v_ids = (raw_packed >> 14) & 0x3FFFF
            p_s = _decode_u14_triton(raw_packed & 0x3FFF)
        else:
            v_ids = tl.load(payload_a_ptr + idx_safe, mask=k_mask, other=0)
            p_s = tl.load(payload_b_ptr + idx_safe, mask=k_mask, other=0.0).to(tl.float32)

        p_s = tl.where(k_mask, p_s, 0.0)
        u_s = tl.load(z_row_ptr + v_ids, mask=k_mask, other=0.0).to(tl.float32)
        z_s = tl.where(k_mask, u_s * inv_T, float("-inf"))

        # Exact logsumexp over retained support S_i
        m_s = tl.max(z_s, axis=0)
        l_s = tl.where(
            m_s == float("-inf"),
            float("-inf"),
            m_s + tl.log(tl.sum(tl.where(k_mask, tl.exp(z_s - m_s), 0.0), axis=0)),
        )

        # Optional CE: capture raw label logit BEFORE masking S_i with -inf
        y_i = -100
        u_label = 0.0
        l_ce_s = float("-inf")
        if HAS_CE:
            y_i = tl.load(labels_ptr + row)
            y_valid = y_i >= 0
            y_safe = tl.where(y_valid, y_i, 0)
            u_label = tl.load(z_row_ptr + y_safe, mask=y_valid, other=0.0).to(tl.float32)
            if NEED_TEMP_CE:
                u_s_masked = tl.where(k_mask, u_s, float("-inf"))
                mu_s = tl.max(u_s_masked, axis=0)
                l_ce_s = tl.where(
                    mu_s == float("-inf"),
                    float("-inf"),
                    mu_s + tl.log(tl.sum(tl.where(k_mask, tl.exp(u_s_masked - mu_s), 0.0), axis=0)),
                )

        # ------------------------------------------------------------------
        # Step B: In-place sparse masking (k_i L2-cached writes of -inf)
        # ------------------------------------------------------------------
        tl.store(z_row_ptr + v_ids, float("-inf"), mask=k_mask)

        # ------------------------------------------------------------------
        # Step C: Coalesced Vocab Scan 1 -> exact L_res = logsumexp_{v not in S_i}
        # ------------------------------------------------------------------
        m_res = float("-inf")
        s_res = 0.0
        m_ce_res = float("-inf")
        s_ce_res = 0.0

        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            u_blk = tl.load(z_row_ptr + v_offs, mask=v_mask, other=float("-inf")).to(tl.float32)
            z_blk = tl.where(v_mask, u_blk * inv_T, float("-inf"))

            blk_max = tl.max(z_blk, axis=0)
            new_m = tl.maximum(m_res, blk_max)
            # Guard when new_m == -inf (all masked tile)
            scale_old = tl.where(m_res == float("-inf"), 0.0, tl.exp(m_res - new_m))
            blk_sum = tl.where(
                new_m == float("-inf"),
                0.0,
                tl.sum(tl.where(z_blk == float("-inf"), 0.0, tl.exp(z_blk - new_m)), axis=0),
            )
            s_res = s_res * scale_old + blk_sum
            m_res = new_m

            if HAS_CE and NEED_TEMP_CE:
                u_m = tl.where(v_mask, u_blk, float("-inf"))
                bmax_c = tl.max(u_m, axis=0)
                new_mc = tl.maximum(m_ce_res, bmax_c)
                sc_old = tl.where(m_ce_res == float("-inf"), 0.0, tl.exp(m_ce_res - new_mc))
                bsum_c = tl.where(
                    new_mc == float("-inf"),
                    0.0,
                    tl.sum(tl.where(u_m == float("-inf"), 0.0, tl.exp(u_m - new_mc)), axis=0),
                )
                s_ce_res = s_ce_res * sc_old + bsum_c
                m_ce_res = new_mc

        l_res = tl.where(s_res > 0.0, m_res + tl.log(s_res), float("-inf"))
        l_full = _logaddexp_scalar(l_s, l_res)
        log_q_res = l_res - l_full
        q_res = tl.where(l_res == float("-inf"), 0.0, tl.exp(log_q_res))

        log_q_s = tl.where(k_mask, z_s - l_full, float("-inf"))
        q_s = tl.where(k_mask, tl.exp(log_q_s), 0.0)

        # ------------------------------------------------------------------
        # Step D: Compute exact row loss & scalar tail gradient coefficients
        # ------------------------------------------------------------------
        kd_loss = 0.0
        kd_grad_scale = norm_scale * kd_weight * T_val  # T^2 * (1/T) = T

        # Tail gradient parameters for Step E:
        # dZ_kd[v] = tail_a * exp(z - l_full) + tail_b * exp(z - l_res)
        tail_a = 0.0
        tail_b = 0.0
        # Sparse support gradient vector for Step F
        grad_s = tl.zeros([K_CAP], dtype=tl.float32)

        if DIV_MODE == 0:
            # Forward KL: division-free!
            p_pos = p_s > 0.0
            log_p_s = tl.where(p_pos, tl.log(tl.where(p_pos, p_s, 1.0)), 0.0)
            term_s = tl.sum(tl.where(p_pos & k_mask, p_s * (log_p_s - log_q_s), 0.0), axis=0)
            term_r = tl.where(r_i > 0.0, r_i * (tl.log(tl.where(r_i > 0.0, r_i, 1.0)) - log_q_res), 0.0)
            kd_loss = T_sq * (term_s + term_r)

            tail_a = kd_grad_scale
            tail_b = -kd_grad_scale * r_i
            grad_s = kd_grad_scale * (q_s - p_s)

        elif DIV_MODE == 1:
            # Reverse KL
            p_safe = tl.maximum(p_s, res_eps)
            r_safe = tl.maximum(r_i, res_eps)
            g_s = tl.where(k_mask, log_q_s - tl.log(p_safe), 0.0)
            g_res = tl.where(l_res == float("-inf"), 0.0, log_q_res - tl.log(r_safe))
            g_bar = tl.sum(q_s * g_s, axis=0) + q_res * g_res
            kd_loss = T_sq * g_bar

            tail_a = kd_grad_scale * (g_res - g_bar)
            tail_b = 0.0
            grad_s = kd_grad_scale * q_s * (g_s - g_bar)

        else:
            # Generalized JSD (DIV_MODE == 2)
            one_m_lam = 1.0 - jsd_lam
            log_lam = tl.log(jsd_lam)
            log_1ml = tl.log(one_m_lam)

            p_pos = p_s > 0.0
            log_p_s = tl.where(p_pos & k_mask, tl.log(tl.where(p_pos, p_s, 1.0)), float("-inf"))
            # Guard padding lanes before subtraction so (-inf) - (-inf) never produces NaN
            a_s = tl.where(k_mask, log_lam + log_p_s, 0.0)
            b_s = tl.where(k_mask, log_1ml + log_q_s, 0.0)
            max_ab_s = tl.maximum(a_s, b_s)
            diff_ab_s = tl.where(p_pos & k_mask, -tl.abs(a_s - b_s), float("-inf"))
            log_m_s = tl.where(
                k_mask,
                tl.where(p_pos, max_ab_s + tl.log(1.0 + tl.exp(diff_ab_s)), b_s),
                0.0,
            )
            log_q_s_safe = tl.where(k_mask, log_q_s, 0.0)
            kl_pm_s = tl.sum(tl.where(p_pos & k_mask, p_s * (log_p_s - log_m_s), 0.0), axis=0)
            diff_qm_s = tl.where(k_mask, log_q_s_safe - log_m_s, 0.0)
            h_s = one_m_lam * diff_qm_s
            kl_qm_s = tl.sum(q_s * diff_qm_s, axis=0)

            r_pos = r_i > 0.0
            log_r = tl.where(r_pos, tl.log(tl.where(r_pos, r_i, 1.0)), float("-inf"))
            has_tail = l_res != float("-inf")
            log_q_res_safe = tl.where(has_tail, log_q_res, 0.0)
            log_m_r = tl.where(
                has_tail,
                tl.where(r_pos, _logaddexp_scalar(log_lam + log_r, log_1ml + log_q_res_safe), log_1ml + log_q_res_safe),
                0.0,
            )
            kl_pm_r = tl.where(r_pos & has_tail, r_i * (log_r - log_m_r), 0.0)
            diff_qm_r = tl.where(has_tail, log_q_res_safe - log_m_r, 0.0)
            h_res = one_m_lam * diff_qm_r
            kl_qm_r = q_res * diff_qm_r

            kd_loss = T_sq * (jsd_lam * (kl_pm_s + kl_pm_r) + one_m_lam * (kl_qm_s + kl_qm_r))
            h_bar = one_m_lam * (kl_qm_s + kl_qm_r)

            tail_a = kd_grad_scale * (h_res - h_bar)
            tail_b = 0.0
            grad_s = kd_grad_scale * q_s * (h_s - h_bar)

        # Optional fused hard-label CE
        total_loss = kd_weight * kd_loss
        l_ce_full = l_full
        ce_active = False
        if HAS_CE:
            ce_active = y_i >= 0
            if NEED_TEMP_CE:
                l_ce_res = tl.where(s_ce_res > 0.0, m_ce_res + tl.log(s_ce_res), float("-inf"))
                l_ce_full = _logaddexp_scalar(l_ce_s, l_ce_res)
            ce_loss = tl.where(ce_active, l_ce_full - u_label, 0.0)
            total_loss = total_loss + ce_weight * ce_loss

        tl.store(loss_out_ptr + row, total_loss)

        ce_grad_scale = tl.where(ce_active, norm_scale * ce_weight, 0.0)

        # ------------------------------------------------------------------
        # Step E: Coalesced Vocab Scan 2 -> in-place dZ_c write across 0..V
        # ------------------------------------------------------------------
        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            u_blk = tl.load(z_row_ptr + v_offs, mask=v_mask, other=float("-inf")).to(tl.float32)
            valid_tail = v_mask & (u_blk != float("-inf"))
            z_blk = tl.where(valid_tail, u_blk * inv_T, float("-inf"))

            q_blk = tl.where(valid_tail, tl.exp(z_blk - l_full), 0.0)
            dz_blk = tail_a * q_blk
            if DIV_MODE == 0:
                q_cond = tl.where(valid_tail & (l_res != float("-inf")), tl.exp(z_blk - l_res), 0.0)
                dz_blk = dz_blk + tail_b * q_cond

            if HAS_CE:
                q_ce_blk = tl.where(
                    valid_tail & ce_active,
                    tl.exp(u_blk - l_ce_full),
                    0.0,
                )
                dz_blk = dz_blk + ce_grad_scale * q_ce_blk

            tl.store(z_row_ptr + v_offs, dz_blk, mask=v_mask)

        # ------------------------------------------------------------------
        # Step F: Scatter exact gradients for sparse support S_i (+ label)
        # ------------------------------------------------------------------
        if HAS_CE:
            q_ce_s = tl.where(k_mask & ce_active, tl.exp(u_s - l_ce_full), 0.0)
            grad_s = grad_s + ce_grad_scale * q_ce_s

        tl.store(z_row_ptr + v_ids, grad_s, mask=k_mask)

        if HAS_CE:
            y_safe = tl.where(ce_active, y_i, 0)
            cur = tl.load(z_row_ptr + y_safe, mask=ce_active, other=0.0).to(tl.float32)
            tl.store(z_row_ptr + y_safe, cur - ce_grad_scale, mask=ce_active)


def _next_power_of_2(x: int) -> int:
    if x <= 16:
        return 16
    return 1 << (x - 1).bit_length()


def launch_triton_sparse_kl_chunk(
    z_chunk: torch.Tensor,          # [C, V] contiguous on CUDA, modified in-place -> dZ_chunk
    row_offsets_chunk: torch.Tensor,# int32[C + 1]
    residuals_chunk: torch.Tensor,  # fp32[C]
    payload_a: torch.Tensor,        # int32[M]
    payload_b: Optional[torch.Tensor],  # fp16[M] or None
    wire_format: WireFormat,
    divergence: Divergence,
    temperature: float,
    norm_scale: float,
    jsd_lambda: float,
    residual_eps: float,
    ce_alpha: float,
    labels_chunk: Optional[torch.Tensor],
    k_max_hint: int,
) -> torch.Tensor:
    """Launch the fused Steps A-F Triton kernel for one chunk [C, V]."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed; cannot launch CUDA Triton kernel.")
    assert z_chunk.is_cuda and z_chunk.is_contiguous()
    c, v = z_chunk.shape
    losses = torch.empty(c, dtype=torch.float32, device=z_chunk.device)

    div_mode = {
        Divergence.FORWARD_KL: 0,
        Divergence.REVERSE_KL: 1,
        Divergence.JSD: 2,
    }[divergence]

    is_packed = wire_format is WireFormat.V2_PACKED_U32
    has_ce = ce_alpha > 0.0 and labels_chunk is not None
    need_temp_ce = has_ce and abs(temperature - 1.0) > 1e-6

    k_cap = _next_power_of_2(max(1, k_max_hint))
    dummy_b = payload_b if payload_b is not None else payload_a
    dummy_labels = (
        labels_chunk.to(torch.int64).contiguous()
        if has_ce
        else row_offsets_chunk  # never dereferenced when HAS_CE=False
    )

    _sparse_kl_fwd_bwd_kernel[(c,)](
        z_chunk,
        z_chunk.stride(0),
        row_offsets_chunk,
        residuals_chunk,
        payload_a,
        dummy_b,
        dummy_labels,
        losses,
        v,
        1.0 / temperature,
        float(temperature),
        float(temperature * temperature),
        float(norm_scale),
        float(1.0 - ce_alpha),
        float(ce_alpha),
        float(jsd_lambda),
        float(residual_eps),
        K_CAP=k_cap,
        DIV_MODE=div_mode,
        IS_PACKED_U32=is_packed,
        HAS_CE=has_ce,
        NEED_TEMP_CE=need_temp_ce,
    )
    return losses
