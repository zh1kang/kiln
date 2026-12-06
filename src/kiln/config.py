"""Configuration and exact byte-budget accounting for kiln."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from kiln.types import AllocatorPolicy, Backend, Divergence, TransportKind, WireFormat

SLAB_ALIGNMENT = 64
HEADER_BYTES = 64


def align_up(n: int, alignment: int = SLAB_ALIGNMENT) -> int:
    """Round byte length `n` up to a multiple of `alignment`."""
    return (n + alignment - 1) // alignment * alignment


def fixed_slab_overhead(num_tokens: int) -> int:
    """Header + 64B-aligned row_offsets (int32[N+1]) + residual_mass (fp32[N])."""
    off_rows = align_up(4 * (num_tokens + 1))
    off_res = align_up(4 * num_tokens)
    return HEADER_BYTES + off_rows + off_res


def compute_slab_bytes(
    num_tokens: int,
    total_entries: int,
    wire_format: WireFormat = WireFormat.V1_SOA_I32_F16,
) -> int:
    """Exact total bytes needed for a contiguous 64B-aligned slab."""
    base = fixed_slab_overhead(num_tokens)
    if wire_format is WireFormat.V1_SOA_I32_F16:
        return base + align_up(4 * total_entries) + align_up(2 * total_entries)
    if wire_format is WireFormat.V2_PACKED_U32:
        return base + align_up(4 * total_entries)
    raise ValueError(f"Unknown wire format: {wire_format}")


@dataclass
class KilnConfig:
    """Unified configuration for the kiln distillation engine."""

    # Budget & adaptive allocation
    byte_budget_per_token: Optional[float] = None
    avg_k: int = 32
    k_min: int = 4
    k_max: int = 256
    allocator: AllocatorPolicy = AllocatorPolicy.KL_GREEDY
    entropy_gamma: float = 1.0
    wire_format: WireFormat = WireFormat.V1_SOA_I32_F16

    # Distillation objective
    divergence: Divergence = Divergence.FORWARD_KL
    jsd_lambda: float = 0.5
    temperature: float = 1.0
    ce_alpha: float = 0.0
    residual_eps: float = 1e-8
    reduction: str = "mean"

    # Execution & memory bounds
    backend: Backend = Backend.AUTO
    chunk_size_bytes: int = 256 * 1024 * 1024  # 256 MB cap on temporary [C, V] logits
    teacher_tile_tokens: int = 1024
    min_chunk_tokens: int = 64
    max_chunk_tokens: int = 2048

    # Async transport
    transport: TransportKind = TransportKind.PINNED_QUEUE
    queue_depth: int = 4
    teacher_mode: str = "off_policy"  # "off_policy" | "on_policy"
    disk_cache_dir: Optional[str] = None
    zmq_endpoint: str = "tcp://127.0.0.1:29555"

    def __post_init__(self) -> None:
        if isinstance(self.allocator, str):
            self.allocator = AllocatorPolicy(self.allocator)
        if isinstance(self.divergence, str):
            self.divergence = Divergence(self.divergence)
        if isinstance(self.backend, str):
            self.backend = Backend(self.backend)
        if isinstance(self.transport, str):
            self.transport = TransportKind(self.transport)
        if isinstance(self.wire_format, str):
            mapping = {
                "soa_i32_f16": WireFormat.V1_SOA_I32_F16,
                "v1_soa_i32_f16": WireFormat.V1_SOA_I32_F16,
                "packed_u32": WireFormat.V2_PACKED_U32,
                "v2_packed_u32": WireFormat.V2_PACKED_U32,
            }
            self.wire_format = mapping[self.wire_format.lower()]

        if self.k_min < 1:
            raise ValueError(f"k_min must be >= 1, got {self.k_min}")
        if self.k_max < self.k_min:
            raise ValueError(f"k_max ({self.k_max}) must be >= k_min ({self.k_min})")
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if not (0.0 <= self.ce_alpha <= 1.0):
            raise ValueError(f"ce_alpha must be in [0, 1], got {self.ce_alpha}")
        if not (0.0 < self.jsd_lambda < 1.0):
            raise ValueError(f"jsd_lambda must be in (0, 1), got {self.jsd_lambda}")
        if self.queue_depth < 1:
            raise ValueError(f"queue_depth must be >= 1, got {self.queue_depth}")

    def entry_budget_for_tokens(self, num_tokens: int) -> int:
        """Compute exact global entry budget M_max for `num_tokens` positions."""
        if num_tokens <= 0:
            return 0
        if self.byte_budget_per_token is not None:
            total_budget_bytes = int(self.byte_budget_per_token * num_tokens)
            overhead = fixed_slab_overhead(num_tokens)
            usable = max(0, total_budget_bytes - overhead)
            raw_entries = usable // self.wire_format.bytes_per_entry
        else:
            raw_entries = num_tokens * self.avg_k

        lo = num_tokens * self.k_min
        hi = num_tokens * self.k_max
        return max(lo, min(hi, raw_entries))

    def chunk_tokens_for_vocab(self, vocab_size: int, elem_bytes: int = 2) -> int:
        """Auto-select row chunk size C keeping temporary [C, V] <= chunk_size_bytes."""
        row_bytes = max(1, vocab_size * elem_bytes)
        c = self.chunk_size_bytes // row_bytes
        return max(self.min_chunk_tokens, min(self.max_chunk_tokens, c))
