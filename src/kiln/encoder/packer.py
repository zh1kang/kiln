"""Sync-free variable-length CSR slab packer (Triton on CUDA, vectorized PyTorch on CPU/MPS)."""

from __future__ import annotations

from typing import Optional

import torch

from kiln.encoder.triton_encoder import HAS_TRITON, triton_pack_slab
from kiln.format.codec_u32 import decode_u14_prob, encode_u14_prob, pack_u32_entries
from kiln.format.slab import KilnSparseBatch
from kiln.types import Backend, WireFormat
from kiln.utils.numerics import reconcile_quantized_probs_and_residual


def pack_topk_to_slab(
    top_ids: torch.Tensor,      # int32/int64 [N, K_max]
    top_probs: torch.Tensor,    # float32 [N, K_max]
    k_per_row: torch.Tensor,    # int32 [N]
    entry_budget: int,
    vocab_size: int,
    wire_format: WireFormat = WireFormat.V1_SOA_I32_F16,
    temperature: float = 1.0,
    batch_id: int = 0,
    k_max_actual: int = 0,
    backing_slab: Optional[torch.Tensor] = None,
    backend: Backend = Backend.AUTO,
) -> KilnSparseBatch:
    """Pack variable-length top-k entries directly into a single contiguous flat slab.

    On CUDA with Triton, executes 100% asynchronously with ZERO CPU-GPU synchronization:
    the slab is pre-sized to `entry_budget` (known on CPU) and populated in-place on GPU.
    """
    n, k_avail = top_ids.shape
    device = top_ids.device

    use_triton = (
        backend is Backend.TRITON
        or (backend is Backend.AUTO and top_ids.is_cuda and HAS_TRITON)
    )

    k_i32 = k_per_row.to(dtype=torch.int32, device=device)
    k_hint = k_max_actual if k_max_actual > 0 else k_avail

    batch = KilnSparseBatch.allocate(
        num_tokens=n,
        max_entries=entry_budget,
        vocab_size=vocab_size,
        wire_format=wire_format,
        temperature=temperature,
        batch_id=batch_id,
        k_max_actual=k_hint,
        device=device,
        backing_slab=backing_slab,
    )

    # Exact prefix sum directly into slab.row_offsets (0..N)
    batch.row_offsets[0] = 0
    if n > 0:
        torch.cumsum(k_i32, dim=0, dtype=torch.int32, out=batch.row_offsets[1:])

    if n == 0 or entry_budget == 0:
        if n > 0:
            batch.residual_mass.fill_(1.0)
        return batch

    if use_triton:
        ids_i32 = top_ids.to(torch.int32).contiguous()
        probs_f32 = top_probs.to(torch.float32).contiguous()
        payload_a = batch.packed_u32 if wire_format is WireFormat.V2_PACKED_U32 else batch.token_ids
        assert payload_a is not None
        triton_pack_slab(
            top_ids=ids_i32,
            top_probs=probs_f32,
            row_offsets=batch.row_offsets,
            residuals_out=batch.residual_mass,
            payload_a_out=payload_a,
            payload_b_out=batch.probs,
            wire_format=wire_format,
        )
        return batch

    # Vectorized PyTorch reference path (CPU / MPS / explicit backend="pytorch")
    col_idx = torch.arange(k_avail, device=device, dtype=torch.int32).unsqueeze(0)
    mask = col_idx < k_i32.unsqueeze(1)
    flat_ids = top_ids[mask].to(torch.int32)
    flat_probs = top_probs[mask].to(torch.float32)
    actual_m = flat_ids.numel()

    if wire_format is WireFormat.V1_SOA_I32_F16:
        assert batch.token_ids is not None and batch.probs is not None

        def _q_f16(p: torch.Tensor):
            pf16 = p.to(torch.float16)
            return pf16, pf16.to(torch.float32)

        q_probs, residuals = reconcile_quantized_probs_and_residual(
            flat_probs, batch.row_offsets, _q_f16
        )
        batch.token_ids[:actual_m].copy_(flat_ids)
        batch.probs[:actual_m].copy_(q_probs)
        batch.residual_mass.copy_(residuals)
    elif wire_format is WireFormat.V2_PACKED_U32:
        assert batch.packed_u32 is not None

        def _q_u14(p: torch.Tensor):
            u14 = encode_u14_prob(p)
            return u14, decode_u14_prob(u14)

        q_u14, residuals = reconcile_quantized_probs_and_residual(
            flat_probs, batch.row_offsets, _q_u14
        )
        packed = ((flat_ids & 0x3FFFF) << 14) | q_u14
        batch.packed_u32[:actual_m].copy_(packed)
        batch.residual_mass.copy_(residuals)
    else:
        raise ValueError(f"Unsupported wire format: {wire_format}")

    return batch
