"""Adaptive probability encoders, budget allocators, and sync-free slab packers."""

from kiln.encoder.allocators import (
    allocate_k,
    allocate_k_cpu_greedy_oracle,
    compute_exact_kl_marginal_gains,
)
from kiln.encoder.packer import pack_topk_to_slab
from kiln.encoder.teacher_scorer import KilnEncoder
from kiln.encoder.triton_encoder import HAS_TRITON, triton_online_lse, triton_pack_slab

__all__ = [
    "HAS_TRITON",
    "KilnEncoder",
    "allocate_k",
    "allocate_k_cpu_greedy_oracle",
    "compute_exact_kl_marginal_gains",
    "pack_topk_to_slab",
    "triton_online_lse",
    "triton_pack_slab",
]
