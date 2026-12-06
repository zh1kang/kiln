"""Chunked teacher scorer + adaptive byte-budgeted probability encoder."""

from __future__ import annotations

from typing import Optional

import torch

from kiln.config import KilnConfig
from kiln.encoder.allocators import allocate_k
from kiln.encoder.packer import pack_topk_to_slab
from kiln.encoder.triton_encoder import HAS_TRITON, triton_online_lse
from kiln.format.slab import KilnSparseBatch
from kiln.types import Backend


class KilnEncoder:
    """Converts teacher hidden states (or logits) into byte-budgeted sparse slabs.

    Never materializes `[N, V]` logits or `[N, V]` softmax probabilities:
    projects teacher hidden states in row tiles `B_t` (default 1024), computes
    1-pass FP32 online `logsumexp`, runs `topk(k_max)` on raw logits, and then
    runs global batch adaptive allocation across all `N` tokens on `[N, k_max]`.
    """

    def __init__(self, config: KilnConfig) -> None:
        self.config = config
        self._batch_counter = 0

    def _next_batch_id(self, batch_id: Optional[int]) -> int:
        if batch_id is not None:
            return batch_id
        bid = self._batch_counter
        self._batch_counter += 1
        return bid

    @torch.no_grad()
    def extract_topk_from_hidden(
        self,
        teacher_hidden: torch.Tensor,       # [N, D]
        lm_head_weight: torch.Tensor,       # [V, D]
        lm_head_bias: Optional[torch.Tensor] = None,
        temperature: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Chunked projection + online-LSE + raw-logit top-K_max (zero full softmax!).

        Returns:
            top_ids:   `int32[N, K_max]`
            top_probs: `float32[N, K_max]` sorted descending
        """
        n, d = teacher_hidden.shape
        v = lm_head_weight.shape[0]
        k_max = min(self.config.k_max, v)
        t = float(self.config.temperature if temperature is None else temperature)
        inv_t = 1.0 / t
        device = teacher_hidden.device

        if n == 0:
            return (
                torch.empty((0, k_max), dtype=torch.int32, device=device),
                torch.empty((0, k_max), dtype=torch.float32, device=device),
            )

        tile = min(n, max(1, self.config.teacher_tile_tokens))
        top_ids_out = torch.empty((n, k_max), dtype=torch.int32, device=device)
        top_probs_out = torch.empty((n, k_max), dtype=torch.float32, device=device)

        use_triton_lse = (
            teacher_hidden.is_cuda
            and HAS_TRITON
            and self.config.backend is not Backend.PYTORCH
        )

        # Reusable tile logits buffer [tile, V] -> bounded peak teacher VRAM!
        z_buf = torch.empty((tile, v), dtype=teacher_hidden.dtype, device=device)
        w = lm_head_weight.to(teacher_hidden.dtype)
        b = lm_head_bias.to(teacher_hidden.dtype) if lm_head_bias is not None else None

        for i0 in range(0, n, tile):
            i1 = min(n, i0 + tile)
            c_len = i1 - i0
            z_tile = z_buf[:c_len]
            torch.matmul(teacher_hidden[i0:i1], w.T, out=z_tile)
            if b is not None:
                z_tile.add_(b)

            # 1. Exact FP32 logsumexp(z / T) without materializing softmax
            if use_triton_lse:
                lse = triton_online_lse(z_tile, temperature=t)
            else:
                lse = torch.logsumexp(z_tile.float() * inv_t, dim=-1)

            # 2. Top-K_max directly on raw logits (monotonic w.r.t. softmax!)
            top_vals, top_idx = torch.topk(z_tile, k=k_max, dim=-1, largest=True, sorted=True)

            # 3. Exponentiate ONLY [c_len, K_max] entries
            top_probs = torch.exp(top_vals.float() * inv_t - lse.unsqueeze(-1))
            top_ids_out[i0:i1].copy_(top_idx.to(torch.int32))
            top_probs_out[i0:i1].copy_(top_probs)

        return top_ids_out, top_probs_out

    @torch.no_grad()
    def extract_topk_from_logits(
        self,
        logits: torch.Tensor,  # [N, V]
        temperature: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract top-K_max from pre-existing logits without full softmax materialization."""
        n, v = logits.shape
        k_max = min(self.config.k_max, v)
        t = float(self.config.temperature if temperature is None else temperature)
        inv_t = 1.0 / t

        use_triton_lse = (
            logits.is_cuda and HAS_TRITON and self.config.backend is not Backend.PYTORCH
        )
        if use_triton_lse:
            lse = triton_online_lse(logits, temperature=t)
        else:
            lse = torch.logsumexp(logits.float() * inv_t, dim=-1)

        top_vals, top_idx = torch.topk(logits, k=k_max, dim=-1, largest=True, sorted=True)
        top_probs = torch.exp(top_vals.float() * inv_t - lse.unsqueeze(-1))
        return top_idx.to(torch.int32), top_probs

    @torch.no_grad()
    def encode_from_topk(
        self,
        top_ids: torch.Tensor,
        top_probs: torch.Tensor,
        vocab_size: int,
        temperature: Optional[float] = None,
        batch_id: Optional[int] = None,
        backing_slab: Optional[torch.Tensor] = None,
    ) -> KilnSparseBatch:
        """Run global adaptive byte-budget allocation + sync-free slab packing."""
        n = top_ids.shape[0]
        t = float(self.config.temperature if temperature is None else temperature)
        bid = self._next_batch_id(batch_id)

        entry_budget = self.config.entry_budget_for_tokens(n)
        k_max_eff = min(self.config.k_max, top_ids.shape[1], vocab_size)
        k_min_eff = min(self.config.k_min, k_max_eff)
        entry_budget = max(n * k_min_eff, min(n * k_max_eff, entry_budget))

        k_per_row = allocate_k(
            top_probs=top_probs,
            vocab_size=vocab_size,
            entry_budget=entry_budget,
            k_min=k_min_eff,
            k_max=k_max_eff,
            policy=self.config.allocator,
            entropy_gamma=self.config.entropy_gamma,
        )

        return pack_topk_to_slab(
            top_ids=top_ids,
            top_probs=top_probs,
            k_per_row=k_per_row,
            entry_budget=entry_budget,
            vocab_size=vocab_size,
            wire_format=self.config.wire_format,
            temperature=t,
            batch_id=bid,
            k_max_actual=k_max_eff,
            backing_slab=backing_slab,
            backend=self.config.backend,
        )

    @torch.no_grad()
    def encode_from_hidden(
        self,
        teacher_hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        lm_head_bias: Optional[torch.Tensor] = None,
        temperature: Optional[float] = None,
        batch_id: Optional[int] = None,
        backing_slab: Optional[torch.Tensor] = None,
    ) -> KilnSparseBatch:
        """Full teacher encoding pipeline from hidden states -> packed flat slab."""
        top_ids, top_probs = self.extract_topk_from_hidden(
            teacher_hidden,
            lm_head_weight,
            lm_head_bias=lm_head_bias,
            temperature=temperature,
        )
        return self.encode_from_topk(
            top_ids=top_ids,
            top_probs=top_probs,
            vocab_size=lm_head_weight.shape[0],
            temperature=temperature,
            batch_id=batch_id,
            backing_slab=backing_slab,
        )

    @torch.no_grad()
    def encode_from_logits(
        self,
        logits: torch.Tensor,
        temperature: Optional[float] = None,
        batch_id: Optional[int] = None,
        backing_slab: Optional[torch.Tensor] = None,
    ) -> KilnSparseBatch:
        """Full teacher encoding pipeline from dense logits -> packed flat slab."""
        top_ids, top_probs = self.extract_topk_from_logits(logits, temperature=temperature)
        return self.encode_from_topk(
            top_ids=top_ids,
            top_probs=top_probs,
            vocab_size=logits.shape[-1],
            temperature=temperature,
            batch_id=batch_id,
            backing_slab=backing_slab,
        )
