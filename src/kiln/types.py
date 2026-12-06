"""Core enums and type definitions for kiln."""

from __future__ import annotations

from enum import Enum, IntEnum


class WireFormat(IntEnum):
    """Binary wire representation for sparse teacher probability targets."""

    V1_SOA_I32_F16 = 1  # token_ids: int32[M], probs: float16[M] (6 bytes/entry)
    V2_PACKED_U32 = 2   # packed: uint32[M] = (token_id:18 | u14_e5m9:14) (4 bytes/entry)

    @property
    def bytes_per_entry(self) -> int:
        if self is WireFormat.V1_SOA_I32_F16:
            return 6
        if self is WireFormat.V2_PACKED_U32:
            return 4
        raise ValueError(f"Unsupported wire format: {self}")

    @property
    def max_vocab_size(self) -> int:
        if self is WireFormat.V1_SOA_I32_F16:
            return (1 << 31) - 1
        if self is WireFormat.V2_PACKED_U32:
            return 1 << 18  # 262,144 (covers Qwen3 151,936 with headroom)
        raise ValueError(f"Unsupported wire format: {self}")


class AllocatorPolicy(str, Enum):
    """Global byte-budget allocation policies across token positions."""

    KL_GREEDY = "kl_greedy"
    MASS_THRESHOLD = "mass_threshold"
    NUCLEUS_BUDGET = "nucleus_budget"
    ENTROPY_PROPORTIONAL = "entropy_proportional"
    FIXED_TOPK = "fixed_topk"


class Divergence(str, Enum):
    """Supported sparse residual-bucketed distillation divergences."""

    FORWARD_KL = "forward_kl"
    REVERSE_KL = "reverse_kl"
    JSD = "jsd"


class Backend(str, Enum):
    """Kernel execution backend."""

    AUTO = "auto"
    PYTORCH = "pytorch"
    TRITON = "triton"


class TransportKind(str, Enum):
    """Asynchronous teacher-to-student slab transport backend."""

    COLOCATED = "colocated"
    PINNED_QUEUE = "pinned_queue"
    P2P = "p2p"
    SHM_IPC = "shm_ipc"
    ZMQ = "zmq"
    DISK_CACHE = "disk_cache"
