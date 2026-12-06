"""Bit-packed V2_PACKED_U32 codec: 18-bit token_id + 14-bit unsigned e5m9 probability.

Layout inside each 32-bit lane (stored as torch.int32 for full CPU/MPS/CUDA/Triton portability):
    bits [31:14] -> token_id (0 .. 262,143; covers Qwen3's 151,936 vocab)
    bits [13:0]  -> u14 e5m9 unsigned float (bias = 31):
        exp_u5 = 0         -> 0.0
        exp_u5 in 1..30    -> (1 + mant_u9 / 512) * 2^(exp_u5 - 31)  in [2^-30, 1.0)
        exp_u5 = 31, m = 0 -> 1.0

Compared to IEEE FP16 (s1e5m10), u14 wastes zero bits on sign or exponents > 0, giving
wider sub-1.0 normal dynamic range (down to 9.3e-10 vs FP16's 6.1e-5) with ~0.19% relative
error while cutting wire & HBM payload by 33% (4 B/entry vs 6 B/entry).
"""

from __future__ import annotations

import torch

TOKEN_ID_BITS = 18
TOKEN_ID_MASK = (1 << TOKEN_ID_BITS) - 1  # 0x3FFFF
U14_BITS = 14
U14_MASK = (1 << U14_BITS) - 1            # 0x3FFF
U14_ONE = 31 << 9                         # exp_u5=31, mant_u9=0 => 1.0
EXP_OFFSET = 127 - 31                     # 96


def encode_u14_prob(probs_fp32: torch.Tensor) -> torch.Tensor:
    """Quantize FP32 probabilities in [0, 1] into 14-bit unsigned e5m9 integers (int32)."""
    p = probs_fp32.to(torch.float32).clamp(0.0, 1.0)
    bits = p.view(torch.int32)

    exp_f32 = (bits >> 23) & 0xFF
    mant_f32 = bits & 0x7FFFFF

    # Round-to-nearest on the top 9 mantissa bits (shift by 14 => rounding bit at 13)
    mant_rounded = mant_f32 + (1 << 13)
    carry = (mant_rounded >> 23) & 1
    exp_f32 = exp_f32 + carry
    mant_u9 = torch.where(carry != 0, torch.zeros_like(mant_rounded), (mant_rounded >> 14) & 0x1FF)

    exp_u5 = exp_f32 - EXP_OFFSET
    is_zero = (p <= 0.0) | (exp_u5 <= 0)
    is_one = exp_u5 >= 31

    normal = ((exp_u5.clamp(0, 31) << 9) | mant_u9).to(torch.int32)
    out = torch.where(is_zero, torch.zeros_like(normal), normal)
    out = torch.where(is_one, torch.full_like(out, U14_ONE), out)
    return out


def decode_u14_prob(u14: torch.Tensor) -> torch.Tensor:
    """Decode 14-bit e5m9 integers (int32) back to FP32 probabilities in [0, 1]."""
    u = u14.to(torch.int32) & U14_MASK
    exp_u5 = (u >> 9) & 0x1F
    mant_u9 = u & 0x1FF
    fp32_bits = torch.where(
        exp_u5 == 0,
        torch.zeros_like(u),
        ((exp_u5 + EXP_OFFSET) << 23) | (mant_u9 << 14),
    )
    return fp32_bits.view(torch.float32)


def pack_u32_entries(token_ids: torch.Tensor, probs_fp32: torch.Tensor) -> torch.Tensor:
    """Pack token_ids (0..262143) and probabilities into contiguous int32[M]."""
    ids = token_ids.to(torch.int32) & TOKEN_ID_MASK
    u14 = encode_u14_prob(probs_fp32)
    return (ids << U14_BITS) | u14


def unpack_u32_entries(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack int32[M] into (token_ids: int32[M], probs: float32[M])."""
    p = packed.to(torch.int32)
    token_ids = (p >> U14_BITS) & TOKEN_ID_MASK
    probs = decode_u14_prob(p & U14_MASK)
    return token_ids, probs
