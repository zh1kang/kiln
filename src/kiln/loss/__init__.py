"""Fused chunked sparse distillation losses."""

from kiln.loss.chunked_autograd import KilnSparseKLFunction
from kiln.loss.functional import kiln_sparse_kl_loss
from kiln.loss.reference import sparse_kl_reference
from kiln.loss.triton_sparse_kl import HAS_TRITON

__all__ = [
    "HAS_TRITON",
    "KilnSparseKLFunction",
    "kiln_sparse_kl_loss",
    "sparse_kl_reference",
]
