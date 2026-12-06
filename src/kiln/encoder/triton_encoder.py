"""Fused Triton kernels for teacher online-LSE, PAVA KL gains, and sync-free slab packing."""

from __future__ import annotations

from typing import Optional

import torch

from kiln.types import WireFormat

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False
    triton = None
    tl = None


if HAS_TRITON:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_V": 2048}, num_warps=4),
            triton.Config({"BLOCK_V": 4096}, num_warps=8),
            triton.Config({"BLOCK_V": 8192}, num_warps=8),
        ],
        key=["V"],
    )
    @triton.jit
    def _online_lse_kernel(
        Z_ptr,
        stride_z_row,
        L_out_ptr,
        V,
        inv_T,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        z_row = Z_ptr + row * stride_z_row
        m = float("-inf")
        s = 0.0
        for v_start in range(0, V, BLOCK_V):
            offs = v_start + tl.arange(0, BLOCK_V)
            mask = offs < V
            z = tl.load(z_row + offs, mask=mask, other=float("-inf")).to(tl.float32)
            z = tl.where(mask, z * inv_T, float("-inf"))
            bmax = tl.max(z, axis=0)
            new_m = tl.maximum(m, bmax)
            scale = tl.where(m == float("-inf"), 0.0, tl.exp(m - new_m))
            bsum = tl.where(
                new_m == float("-inf"),
                0.0,
                tl.sum(tl.where(mask, tl.exp(z - new_m), 0.0), axis=0),
            )
            s = s * scale + bsum
            m = new_m
        lse = m + tl.log(tl.maximum(s, 1e-38))
        tl.store(L_out_ptr + row, lse)

    @triton.jit
    def _encode_u14_triton(probs_fp32):
        p = tl.minimum(tl.maximum(probs_fp32, 0.0), 1.0)
        bits = p.to(tl.int32, bitcast=True)
        exp_f32 = (bits >> 23) & 0xFF
        mant_f32 = bits & 0x7FFFFF

        mant_r = mant_f32 + 8192  # 1 << 13
        carry = (mant_r >> 23) & 1
        exp_f32 = exp_f32 + carry
        mant_u9 = tl.where(carry != 0, 0, (mant_r >> 14) & 0x1FF)

        exp_u5 = exp_f32 - 96
        is_zero = (p <= 0.0) | (exp_u5 <= 0)
        is_one = exp_u5 >= 31
        normal = (tl.minimum(tl.maximum(exp_u5, 0), 31) << 9) | mant_u9
        out = tl.where(is_zero, 0, normal)
        out = tl.where(is_one, 31 << 9, out)
        return out

    @triton.jit
    def _decode_u14_triton(u14_i32):
        exp_u5 = (u14_i32 >> 9) & 0x1F
        mant_u9 = u14_i32 & 0x1FF
        fp32_bits = tl.where(exp_u5 == 0, 0, ((exp_u5 + 96) << 23) | (mant_u9 << 14))
        return fp32_bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _pack_slab_kernel(
        top_ids_ptr,        # int32[N, K_max]
        stride_id_row,
        top_probs_ptr,      # fp32[N, K_max]
        stride_p_row,
        row_offsets_ptr,    # int32[N + 1]
        residuals_out_ptr,  # fp32[N]
        payload_a_out_ptr,  # int32[M_cap] (token_ids in V1, packed_u32 in V2)
        payload_b_out_ptr,  # fp16[M_cap]  (probs in V1, unused in V2)
        K_CAP: tl.constexpr,
        IS_PACKED_U32: tl.constexpr,
    ):
        """Sync-free per-row packer with exact FP32 residual reconciliation."""
        row = tl.program_id(0)
        start = tl.load(row_offsets_ptr + row)
        end = tl.load(row_offsets_ptr + row + 1)
        k_i = end - start

        offs = tl.arange(0, K_CAP)
        mask = offs < k_i

        ids = tl.load(top_ids_ptr + row * stride_id_row + offs, mask=mask, other=0).to(tl.int32)
        probs = tl.load(top_probs_ptr + row * stride_p_row + offs, mask=mask, other=0.0).to(tl.float32)
        probs = tl.where(mask, probs, 0.0)

        if IS_PACKED_U32:
            u14 = _encode_u14_triton(probs)
            deq = tl.where(mask, _decode_u14_triton(u14), 0.0)
            row_sum = tl.sum(deq, axis=0)
            # Reconcile if quantized sum slightly exceeds 1.0 due to rounding
            excess = tl.maximum(row_sum - 1.0, 0.0)
            if excess > 0.0:
                probs = tl.where(offs == 0, tl.maximum(probs - excess - 1e-4, 0.0), probs)
                u14 = _encode_u14_triton(probs)
                deq = tl.where(mask, _decode_u14_triton(u14), 0.0)
                row_sum = tl.sum(deq, axis=0)
            packed = ((ids & 0x3FFFF) << 14) | u14
            tl.store(payload_a_out_ptr + start + offs, packed, mask=mask)
        else:
            p_f16 = probs.to(tl.float16)
            deq = tl.where(mask, p_f16.to(tl.float32), 0.0)
            row_sum = tl.sum(deq, axis=0)
            excess = tl.maximum(row_sum - 1.0, 0.0)
            if excess > 0.0:
                probs = tl.where(offs == 0, tl.maximum(probs - excess - 1e-4, 0.0), probs)
                p_f16 = probs.to(tl.float16)
                deq = tl.where(mask, p_f16.to(tl.float32), 0.0)
                row_sum = tl.sum(deq, axis=0)
            tl.store(payload_a_out_ptr + start + offs, ids, mask=mask)
            tl.store(payload_b_out_ptr + start + offs, p_f16, mask=mask)

        res = tl.maximum(1.0 - row_sum, 0.0)
        tl.store(residuals_out_ptr + row, res)

    @triton.jit
    def _radix_hist_pass_kernel(
        bits_ptr,       # int32[M] (non-negative fp32 bit patterns)
        state_ptr,      # int32[2]: [prefix_bits, rem_rank]
        hist_ptr,       # int32[256]
        M,
        shift: tl.constexpr,
        prefix_mask: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        prefix = tl.load(state_ptr + 0)

        local_hist = tl.zeros([256], dtype=tl.int32)
        start = pid * BLOCK_M
        stride = n_progs * BLOCK_M
        offs_base = tl.arange(0, BLOCK_M)

        idx = start
        while idx < M:
            offs = idx + offs_base
            valid = offs < M
            b = tl.load(bits_ptr + offs, mask=valid, other=0)
            # Canonicalize -0.0 (0x80000000) to +0.0 (0)
            b = tl.where(b == -2147483648, 0, b)
            if prefix_mask != 0:
                match = valid & ((b & prefix_mask) == prefix)
            else:
                match = valid
            buckets = (b >> shift) & 0xFF
            local_hist += tl.histogram(buckets, 256, mask=match)
            idx += stride

        tl.atomic_add(hist_ptr + tl.arange(0, 256), local_hist)

    @triton.jit
    def _radix_pick_bucket_kernel(
        state_ptr,      # int32[2]: [prefix_bits, rem_rank]
        hist_ptr,       # int32[256] (zeroed on exit for next pass)
        shift: tl.constexpr,
    ):
        offs = tl.arange(0, 256)
        h = tl.load(hist_ptr + offs)
        rem_rank = tl.load(state_ptr + 1)
        prefix = tl.load(state_ptr + 0)

        total = tl.sum(h, axis=0)
        inc_asc = tl.cumsum(h, axis=0)
        count_gt = total - inc_asc
        count_ge = count_gt + h

        is_winner = (count_gt < rem_rank) & (count_ge >= rem_rank)
        b_star = tl.sum(tl.where(is_winner, offs, 0), axis=0)
        gt_star = tl.sum(tl.where(is_winner, count_gt, 0), axis=0)

        tl.store(state_ptr + 0, prefix | (b_star << shift))
        tl.store(state_ptr + 1, rem_rank - gt_star)
        tl.store(hist_ptr + offs, 0)


def _next_pow2(x: int) -> int:
    if x <= 16:
        return 16
    return 1 << (x - 1).bit_length()


def triton_online_lse(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """1-pass FP32 logsumexp(logits / T) over [B_t, V] without materializing softmax."""
    if not HAS_TRITON or not logits.is_cuda:
        return torch.logsumexp(logits.float() / temperature, dim=-1)
    b, v = logits.shape
    out = torch.empty(b, dtype=torch.float32, device=logits.device)
    _online_lse_kernel[(b,)](
        logits,
        logits.stride(0),
        out,
        v,
        1.0 / float(temperature),
    )
    return out


def triton_pack_slab(
    top_ids: torch.Tensor,
    top_probs: torch.Tensor,
    row_offsets: torch.Tensor,
    residuals_out: torch.Tensor,
    payload_a_out: torch.Tensor,
    payload_b_out: Optional[torch.Tensor],
    wire_format: WireFormat,
) -> None:
    """Launch sync-free GPU slab packer writing directly into pre-allocated slab views."""
    if not HAS_TRITON or not top_ids.is_cuda:
        raise RuntimeError("triton_pack_slab requires CUDA and Triton.")
    n, k_max = top_ids.shape
    if n == 0:
        return
    k_cap = _next_pow2(k_max)
    is_packed = wire_format is WireFormat.V2_PACKED_U32
    dummy_b = payload_b_out if payload_b_out is not None else payload_a_out
    _pack_slab_kernel[(n,)](
        top_ids,
        top_ids.stride(0),
        top_probs,
        top_probs.stride(0),
        row_offsets,
        residuals_out,
        payload_a_out,
        dummy_b,
        K_CAP=k_cap,
        IS_PACKED_U32=is_packed,
    )


def triton_radix_kth_largest_nonneg_fp32(
    flat_scores: torch.Tensor,  # 1D contiguous float32 >= 0 on CUDA
    k_largest: int,             # 1-indexed (1 = max, M = min)
) -> torch.Tensor:
    """Sync-free exact 4-pass 256-bin GPU radix select (~0.15 ms for 2M floats vs 13.6 ms kthvalue)."""
    if not HAS_TRITON or not flat_scores.is_cuda:
        raise RuntimeError("triton_radix_kth_largest_nonneg_fp32 requires CUDA and Triton.")
    x = flat_scores.contiguous()
    m = x.numel()
    bits = x.view(torch.int32)
    device = x.device

    # Avoid torch.tensor([0, k_largest], device=device) which triggers a CUDA sync!
    state = torch.zeros(2, dtype=torch.int32, device=device)
    state[1].fill_(int(k_largest))
    hist = torch.zeros(256, dtype=torch.int32, device=device)

    block_m = 2048
    n_blocks = min(256, max(1, (m + block_m - 1) // block_m))

    passes = [
        (24, 0),
        (16, -16777216),     # 0xFF000000 as signed int32
        (8, -65536),         # 0xFFFF0000 as signed int32
        (0, -256),           # 0xFFFFFF00 as signed int32
    ]
    for shift, pmask in passes:
        _radix_hist_pass_kernel[(n_blocks,)](
            bits, state, hist, m, shift=shift, prefix_mask=pmask, BLOCK_M=block_m, num_warps=8
        )
        _radix_pick_bucket_kernel[(1,)](state, hist, shift=shift, num_warps=4)

    return state[0].view(torch.float32)
