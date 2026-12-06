"""Numerical stability utilities for log-space probability and residual arithmetic."""

from __future__ import annotations

import torch


def logaddexp_safe(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Numerically safe log(exp(a) + exp(b)) handling (-inf, -inf) without NaN."""
    both_neg_inf = torch.isneginf(a) & torch.isneginf(b)
    out = torch.logaddexp(a, b)
    return torch.where(both_neg_inf, torch.full_like(out, float("-inf")), out)


def reconcile_quantized_probs_and_residual(
    probs_fp32: torch.Tensor,
    row_offsets: torch.Tensor,
    quantize_fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize flat sparse probabilities and compute FP32-reconciled residuals.

    Ensures sum_j fp32(quant(p_{i,j})) + r_i == 1.0 (with r_i >= 0) for every row i,
    preventing negative-KL drift caused by FP16/u14 round-up.
    """
    n_rows = row_offsets.numel() - 1
    device = probs_fp32.device

    q_probs, dequant_fp32 = quantize_fn(probs_fp32)
    if n_rows == 0:
        return q_probs, torch.empty(0, dtype=torch.float32, device=device)

    lengths = row_offsets[1:] - row_offsets[:-1]
    row_ids = torch.repeat_interleave(
        torch.arange(n_rows, device=device, dtype=torch.long), lengths.long()
    )
    row_sums = torch.zeros(n_rows, dtype=torch.float32, device=device)
    if dequant_fp32.numel() > 0:
        row_sums.scatter_add_(0, row_ids, dequant_fp32)

    # If quantization rounded sum slightly above 1.0, adjust the leading (largest)
    # entry of affected rows downward so sum <= 1.0 strictly.
    excess = row_sums - 1.0
    over_mask = (excess > 0.0) & (lengths > 0)
    if over_mask.any():
        first_idx = row_offsets[:-1][over_mask].long()
        adjusted = (probs_fp32[first_idx] - excess[over_mask] - 1e-4).clamp(min=0.0)
        probs_fixed = probs_fp32.clone()
        probs_fixed[first_idx] = adjusted
        q_probs, dequant_fp32 = quantize_fn(probs_fixed)
        row_sums.zero_()
        if dequant_fp32.numel() > 0:
            row_sums.scatter_add_(0, row_ids, dequant_fp32)

    residuals = (1.0 - row_sums).clamp(min=0.0)
    return q_probs, residuals
