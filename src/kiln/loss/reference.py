"""Exact FP64/FP32 PyTorch reference implementation for sparse residual-bucketed KD losses.

Used as the mathematical ground-truth oracle for gradcheck, unit tests, and Triton parity.
"""

from __future__ import annotations

from typing import Optional

import torch

from kiln.format.slab import KilnSparseBatch
from kiln.types import Divergence


def sparse_kl_reference(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    sparse_batch: KilnSparseBatch,
    bias: Optional[torch.Tensor] = None,
    divergence: Divergence = Divergence.FORWARD_KL,
    jsd_lambda: float = 0.5,
    temperature: Optional[float] = None,
    ce_alpha: float = 0.0,
    labels: Optional[torch.Tensor] = None,
    residual_eps: float = 1e-8,
    reduction: str = "mean",
    compute_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Exact dense-logit reference over the coarsened (S_i, residual) distribution.

    Materializes [N, V] logits in `compute_dtype` (default FP64) and delegates gradients
    to PyTorch autograd. Never use in production for large N*V — for tests & gradcheck only.
    """
    n, _ = hidden.shape
    v = weight.shape[0]
    if n == 0:
        return hidden.sum() * 0.0

    t = float(sparse_batch.temperature if temperature is None else temperature)
    inv_t = 1.0 / t

    u = hidden.to(compute_dtype) @ weight.to(compute_dtype).T
    if bias is not None:
        u = u + bias.to(compute_dtype)
    z = u * inv_t

    row_offsets = sparse_batch.row_offsets.detach().cpu().tolist()
    residuals = sparse_batch.residual_mass.to(device=hidden.device, dtype=compute_dtype)
    tok_ids_all, probs_all = sparse_batch.decode_v1_views()
    tok_ids_all = tok_ids_all.to(device=hidden.device, dtype=torch.long)
    probs_all = probs_all.to(device=hidden.device, dtype=compute_dtype)

    losses = []
    for i in range(n):
        start, end = row_offsets[i], row_offsets[i + 1]
        ids_i = tok_ids_all[start:end]
        p_i = probs_all[start:end]
        r_i = residuals[i]

        z_i = z[i]
        # Exact log-space partition into S_i and S_i^c (avoids 1 - sum(q_s) cancellation)
        mask = torch.zeros(v, dtype=torch.bool, device=hidden.device)
        mask[ids_i] = True
        z_s = z_i[ids_i]
        z_res_vals = z_i[~mask]

        l_s = torch.logsumexp(z_s, dim=0) if ids_i.numel() > 0 else torch.tensor(
            float("-inf"), dtype=compute_dtype, device=hidden.device
        )
        l_res = torch.logsumexp(z_res_vals, dim=0) if z_res_vals.numel() > 0 else torch.tensor(
            float("-inf"), dtype=compute_dtype, device=hidden.device
        )
        l_full = torch.logaddexp(l_s, l_res)

        log_q_s = z_s - l_full
        log_q_res = l_res - l_full
        q_s = torch.exp(log_q_s)
        q_res = torch.exp(log_q_res)

        if divergence is Divergence.FORWARD_KL:
            # sum p * (log p - log q) + r * (log r - log q_res)
            term_s = torch.where(
                p_i > 0.0,
                p_i * (torch.log(p_i.clamp(min=1e-30)) - log_q_s),
                torch.zeros_like(p_i),
            ).sum()
            if r_i.item() > 0.0:
                term_r = r_i * (torch.log(r_i) - log_q_res)
            else:
                term_r = torch.zeros((), dtype=compute_dtype, device=hidden.device)
            kd_i = (t * t) * (term_s + term_r)

        elif divergence is Divergence.REVERSE_KL:
            p_safe = p_i.clamp(min=residual_eps)
            r_safe = r_i.clamp(min=residual_eps)
            term_s = (q_s * (log_q_s - torch.log(p_safe))).sum()
            term_r = q_res * (log_q_res - torch.log(r_safe))
            kd_i = (t * t) * (term_s + term_r)

        elif divergence is Divergence.JSD:
            lam = jsd_lambda
            one_m_lam = 1.0 - lam
            log_lam = torch.log(torch.tensor(lam, dtype=compute_dtype, device=hidden.device))
            log_1ml = torch.log(torch.tensor(one_m_lam, dtype=compute_dtype, device=hidden.device))

            # Log-space mixture log(lam*p + (1-lam)*q) for stability
            log_p_s = torch.where(
                p_i > 0.0,
                torch.log(p_i.clamp(min=1e-30)),
                torch.full_like(p_i, float("-inf")),
            )
            log_m_s = torch.logaddexp(log_lam + log_p_s, log_1ml + log_q_s)
            kl_pm_s = torch.where(p_i > 0.0, p_i * (log_p_s - log_m_s), torch.zeros_like(p_i)).sum()
            kl_qm_s = (q_s * (log_q_s - log_m_s)).sum()

            if r_i.item() > 0.0:
                log_r = torch.log(r_i)
                log_m_r = torch.logaddexp(log_lam + log_r, log_1ml + log_q_res)
                kl_pm_r = r_i * (log_r - log_m_r)
            else:
                log_m_r = log_1ml + log_q_res
                kl_pm_r = torch.zeros((), dtype=compute_dtype, device=hidden.device)
            kl_qm_r = q_res * (log_q_res - log_m_r)
            kd_i = (t * t) * (lam * (kl_pm_s + kl_pm_r) + one_m_lam * (kl_qm_s + kl_qm_r))
        else:
            raise ValueError(f"Unsupported divergence: {divergence}")

        loss_i = (1.0 - ce_alpha) * kd_i
        if ce_alpha > 0.0 and labels is not None:
            y_i = int(labels[i].item())
            if y_i != -100:
                l_ce = torch.logsumexp(u[i], dim=0)
                ce_i = l_ce - u[i, y_i]
                loss_i = loss_i + ce_alpha * ce_i

        losses.append(loss_i)

    per_tok = torch.stack(losses)
    if reduction == "mean":
        return per_tok.mean()
    if reduction == "sum":
        return per_tok.sum()
    if reduction == "none":
        return per_tok
    raise ValueError(f"Unsupported reduction: {reduction}")
