"""Zero-copy flat-slab container for variable-length sparse teacher distributions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from kiln.config import HEADER_BYTES, align_up, compute_slab_bytes
from kiln.format.codec_u32 import unpack_u32_entries
from kiln.format.header import KilnSlabHeader
from kiln.types import WireFormat


def compute_slab_layout(
    num_tokens: int,
    total_entries: int,
    wire_format: WireFormat,
) -> tuple[int, int, int, int, int]:
    """Compute 64-byte-aligned byte offsets: (off_rows, off_res, off_a, off_b, total_bytes)."""
    off_rows = HEADER_BYTES
    off_res = off_rows + align_up(4 * (num_tokens + 1))
    off_a = off_res + align_up(4 * num_tokens)
    if wire_format is WireFormat.V1_SOA_I32_F16:
        off_b = off_a + align_up(4 * total_entries)
        total_bytes = off_b + align_up(2 * total_entries)
    elif wire_format is WireFormat.V2_PACKED_U32:
        off_b = 0
        total_bytes = off_a + align_up(4 * total_entries)
    else:
        raise ValueError(f"Unsupported wire format: {wire_format}")
    return off_rows, off_res, off_a, off_b, total_bytes


_PINNED_HDR_RING: Optional[list[torch.Tensor]] = None
_PINNED_HDR_IDX = 0


def _write_header_async(slab: torch.Tensor, header: KilnSlabHeader) -> None:
    """Write 64B header into slab[0:64] without triggering CUDA host synchronization."""
    global _PINNED_HDR_RING, _PINNED_HDR_IDX
    hdr_view = torch.frombuffer(bytearray(header.pack()), dtype=torch.uint8)
    if slab.is_cuda:
        if _PINNED_HDR_RING is None:
            _PINNED_HDR_RING = [
                torch.empty(HEADER_BYTES, dtype=torch.uint8, pin_memory=True) for _ in range(16)
            ]
        slot = _PINNED_HDR_RING[_PINNED_HDR_IDX]
        _PINNED_HDR_IDX = (_PINNED_HDR_IDX + 1) & 15
        slot.copy_(hdr_view)
        slab[:HEADER_BYTES].copy_(slot, non_blocking=True)
    else:
        slab[:HEADER_BYTES].copy_(hdr_view)


def _slice_view(
    slab: torch.Tensor,
    byte_offset: int,
    count: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Zero-copy typed tensor view into a contiguous uint8 slab."""
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    end = byte_offset + count * elem_bytes
    if count == 0:
        return torch.empty(0, dtype=dtype, device=slab.device)
    return slab[byte_offset:end].view(dtype)


@dataclass
class KilnSparseBatch:
    """Zero-copy view of one packed adaptive sparse teacher batch.

    All tensor fields (`row_offsets`, `residual_mass`, `token_ids`/`probs` or `packed_u32`)
    point directly into `slab` (a single contiguous 64B-aligned `uint8` tensor), enabling
    single-DMA GPU/CPU/IPC transfer with zero serialization overhead.
    """

    header: KilnSlabHeader
    slab: torch.Tensor  # uint8[>= total_bytes]
    row_offsets: torch.Tensor  # int32[N + 1]
    residual_mass: torch.Tensor  # float32[N]
    token_ids: Optional[torch.Tensor] = None  # int32[M] (V1)
    probs: Optional[torch.Tensor] = None      # float16[M] (V1)
    packed_u32: Optional[torch.Tensor] = None # int32[M] (V2)

    @property
    def num_tokens(self) -> int:
        return self.header.num_tokens

    @property
    def total_entries(self) -> int:
        return self.header.total_entries

    @property
    def vocab_size(self) -> int:
        return self.header.vocab_size

    @property
    def temperature(self) -> float:
        return self.header.temperature

    @property
    def wire_format(self) -> WireFormat:
        return self.header.wire_format

    @property
    def device(self) -> torch.device:
        return self.slab.device

    @property
    def valid_bytes(self) -> int:
        return self.header.total_bytes

    def valid_slab_bytes(self) -> torch.Tensor:
        """Contiguous uint8 slice containing exactly the valid wire bytes."""
        return self.slab[: self.header.total_bytes]

    def decode_v1_views(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (token_ids: int32[M], probs_fp32: float32[M]) regardless of wire format."""
        if self.wire_format is WireFormat.V1_SOA_I32_F16:
            assert self.token_ids is not None and self.probs is not None
            return self.token_ids, self.probs.to(torch.float32)
        assert self.packed_u32 is not None
        return unpack_u32_entries(self.packed_u32)

    @classmethod
    def allocate(
        cls,
        num_tokens: int,
        max_entries: int,
        vocab_size: int,
        wire_format: WireFormat = WireFormat.V1_SOA_I32_F16,
        temperature: float = 1.0,
        batch_id: int = 0,
        k_max_actual: int = 0,
        device: torch.device | str = "cpu",
        pin_memory: bool = False,
        backing_slab: Optional[torch.Tensor] = None,
    ) -> "KilnSparseBatch":
        """Pre-allocate (or reuse) a single flat slab and return zero-copy typed views."""
        if vocab_size > wire_format.max_vocab_size:
            raise ValueError(
                f"vocab_size={vocab_size} exceeds {wire_format.name} max {wire_format.max_vocab_size}"
            )
        off_rows, off_res, off_a, off_b, total_bytes = compute_slab_layout(
            num_tokens, max_entries, wire_format
        )
        if backing_slab is not None:
            if backing_slab.dtype != torch.uint8 or backing_slab.numel() < total_bytes:
                raise ValueError(
                    f"backing_slab too small ({backing_slab.numel()} < {total_bytes}) or wrong dtype"
                )
            slab = backing_slab
        else:
            slab = torch.empty(
                total_bytes,
                dtype=torch.uint8,
                device=device,
                pin_memory=pin_memory and torch.device(device).type == "cpu",
            )

        header = KilnSlabHeader(
            wire_format=wire_format,
            num_tokens=num_tokens,
            total_entries=max_entries,
            vocab_size=vocab_size,
            temperature=temperature,
            batch_id=batch_id,
            off_row_offsets=off_rows,
            off_residuals=off_res,
            off_payload_a=off_a,
            off_payload_b=off_b,
            total_bytes=total_bytes,
            k_max_actual=k_max_actual,
        )
        _write_header_async(slab, header)

        return cls.from_slab(slab, header=header)

    @classmethod
    def from_slab(
        cls,
        slab: torch.Tensor,
        header: Optional[KilnSlabHeader] = None,
    ) -> "KilnSparseBatch":
        """Reconstruct zero-copy typed views from a flat uint8 slab tensor."""
        if slab.dtype != torch.uint8 or slab.ndim != 1:
            raise ValueError(f"Expected 1D uint8 slab, got {slab.dtype} {tuple(slab.shape)}")
        if header is None:
            hdr_bytes = slab[:HEADER_BYTES].detach().cpu().numpy().tobytes()
            header = KilnSlabHeader.unpack(hdr_bytes)

        n = header.num_tokens
        m = header.total_entries
        row_offsets = _slice_view(slab, header.off_row_offsets, n + 1, torch.int32)
        residual_mass = _slice_view(slab, header.off_residuals, n, torch.float32)

        if header.wire_format is WireFormat.V1_SOA_I32_F16:
            token_ids = _slice_view(slab, header.off_payload_a, m, torch.int32)
            probs = _slice_view(slab, header.off_payload_b, m, torch.float16)
            return cls(
                header=header,
                slab=slab,
                row_offsets=row_offsets,
                residual_mass=residual_mass,
                token_ids=token_ids,
                probs=probs,
            )
        if header.wire_format is WireFormat.V2_PACKED_U32:
            packed = _slice_view(slab, header.off_payload_a, m, torch.int32)
            return cls(
                header=header,
                slab=slab,
                row_offsets=row_offsets,
                residual_mass=residual_mass,
                packed_u32=packed,
            )
        raise ValueError(f"Unsupported wire format: {header.wire_format}")

    def to(self, device: torch.device | str, non_blocking: bool = True) -> "KilnSparseBatch":
        """Single-DMA transfer of the entire batch to target device."""
        target = torch.device(device)
        if self.slab.device == target:
            return self
        new_slab = self.valid_slab_bytes().to(target, non_blocking=non_blocking)
        return KilnSparseBatch.from_slab(new_slab, header=self.header)

    def copy_into(
        self,
        dst_slab: torch.Tensor,
        non_blocking: bool = True,
    ) -> "KilnSparseBatch":
        """Single-DMA copy into a pre-allocated destination slab (ring buffer / staging)."""
        nbytes = self.header.total_bytes
        dst_slab[:nbytes].copy_(self.slab[:nbytes], non_blocking=non_blocking)
        return KilnSparseBatch.from_slab(dst_slab, header=self.header)

    @staticmethod
    def max_slab_bytes(
        num_tokens: int,
        max_entries: int,
        wire_format: WireFormat = WireFormat.V1_SOA_I32_F16,
    ) -> int:
        return compute_slab_bytes(num_tokens, max_entries, wire_format)
