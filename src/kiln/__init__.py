"""kiln — A bandwidth-efficient, adaptive byte-budgeted distillation engine."""

from kiln.config import KilnConfig, compute_slab_bytes, fixed_slab_overhead
from kiln.encoder import KilnEncoder, allocate_k, compute_exact_kl_marginal_gains, pack_topk_to_slab
from kiln.format import KilnSlabHeader, KilnSparseBatch
from kiln.loss import kiln_sparse_kl_loss, sparse_kl_reference
from kiln.trainer import (
    AsyncTeacherWorker,
    KilnDistillationEngine,
    KilnDistillationTrainer,
    TeacherJob,
    verify_model_pair_compatibility,
    verify_tokenizer_compatibility,
)
from kiln.transport import (
    CudaP2PRingBufferTransport,
    DiskSlabReader,
    DiskSlabWriter,
    PinnedRingBufferTransport,
    ShmIpcTransport,
    TransportChannel,
    TransportTelemetry,
)
from kiln.types import AllocatorPolicy, Backend, Divergence, TransportKind, WireFormat

__version__ = "0.1.0"

__all__ = [
    "AllocatorPolicy",
    "AsyncTeacherWorker",
    "Backend",
    "CudaP2PRingBufferTransport",
    "DiskSlabReader",
    "DiskSlabWriter",
    "Divergence",
    "KilnConfig",
    "KilnDistillationEngine",
    "KilnDistillationTrainer",
    "KilnEncoder",
    "KilnSlabHeader",
    "KilnSparseBatch",
    "PinnedRingBufferTransport",
    "ShmIpcTransport",
    "TeacherJob",
    "TransportChannel",
    "TransportKind",
    "TransportTelemetry",
    "WireFormat",
    "__version__",
    "allocate_k",
    "compute_exact_kl_marginal_gains",
    "compute_slab_bytes",
    "fixed_slab_overhead",
    "kiln_sparse_kl_loss",
    "pack_topk_to_slab",
    "sparse_kl_reference",
    "verify_model_pair_compatibility",
    "verify_tokenizer_compatibility",
]
