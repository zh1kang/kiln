"""Unified public API for kiln's fused chunked sparse distillation loss."""

from __future__ import annotations

from typing import Optional

import torch

from kiln.config import KilnConfig
from kiln.format.slab import KilnSparseBatch
from kiln.loss.chunked_autograd import KilnSparseKLFunction, resolve_use_triton
from kiln.types import Backend, Divergence


def kiln_sparse_kl_loss(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    sparse_batch: KilnSparseBatch,
    lm_head_bias: Optional[torch.Tensor] = None,
    *,
    config: Optional[KilnConfig] = None,
    divergence: Optional[Divergence | str] = None,
    jsd_lambda: Optional[float] = None,
    temperature: Optional[float] = None,
    ce_alpha: Optional[float] = None,
    labels: Optional[torch.Tensor] = None,
    residual_eps: Optional[float] = None,
    reduction: Optional[str] = None,
    chunk_tokens: Optional[int] = None,
    backend: Optional[Backend | str] = None,
) -> torch.Tensor:
    """Compute fused chunked sparse residual-bucketed distillation loss.

    Args:
        hidden: Supervised student hidden states `[N, D]` before `lm_head`.
        lm_head_weight: Student LM-head weight `[V, D]`.
        sparse_batch: Adaptive variable-length packed teacher distribution slab.
        lm_head_bias: Optional LM-head bias `[V]`.
        config: Optional `KilnConfig`; explicit keyword arguments override config values.
    """
    cfg = config if config is not None else KilnConfig()

    div = cfg.divergence if divergence is None else (
        Divergence(divergence) if isinstance(divergence, str) else divergence
    )
    lam = cfg.jsd_lambda if jsd_lambda is None else jsd_lambda
    temp = float(sparse_batch.temperature) if temperature is None else float(temperature)
    alpha = cfg.ce_alpha if ce_alpha is None else float(ce_alpha)
    eps = cfg.residual_eps if residual_eps is None else float(residual_eps)
    red = cfg.reduction if reduction is None else reduction
    be = cfg.backend if backend is None else (
        Backend(backend) if isinstance(backend, str) else backend
    )

    if chunk_tokens is None:
        elem_bytes = hidden.element_size()
        chunk_tokens = cfg.chunk_tokens_for_vocab(lm_head_weight.shape[0], elem_bytes=elem_bytes)

    use_triton = resolve_use_triton(hidden, be)
    return KilnSparseKLFunction.apply(
        hidden,
        lm_head_weight,
        lm_head_bias,
        sparse_batch,
        div,
        lam,
        temp,
        alpha,
        labels,
        eps,
        red,
        chunk_tokens,
        use_triton,
    )
