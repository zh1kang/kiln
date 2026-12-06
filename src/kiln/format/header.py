"""64-byte binary ABI header for flat-slab kiln payloads."""

from __future__ import annotations

import struct
from dataclasses import dataclass

from kiln.config import HEADER_BYTES
from kiln.types import WireFormat

KILN_MAGIC = b"KILN"
KILN_VERSION = 1

# Little-endian 64-byte struct:
# 4s H B B I I I f Q I I I I I I Q  => 4+2+1+1+4+4+4+4+8+4+4+4+4+4+4+8 = 64 bytes
_HEADER_STRUCT = struct.Struct("<4sHBBIIIfQIIIIIIQ")
assert _HEADER_STRUCT.size == HEADER_BYTES


@dataclass(frozen=True)
class KilnSlabHeader:
    """Self-describing 64-byte header at offset 0 of every kiln slab."""

    wire_format: WireFormat
    num_tokens: int
    total_entries: int
    vocab_size: int
    temperature: float
    batch_id: int
    off_row_offsets: int
    off_residuals: int
    off_payload_a: int
    off_payload_b: int
    total_bytes: int
    k_max_actual: int
    flags: int = 0
    version: int = KILN_VERSION
    reserved: int = 0

    def pack(self) -> bytes:
        return _HEADER_STRUCT.pack(
            KILN_MAGIC,
            self.version,
            int(self.wire_format),
            self.flags,
            self.num_tokens,
            self.total_entries,
            self.vocab_size,
            float(self.temperature),
            self.batch_id,
            self.off_row_offsets,
            self.off_residuals,
            self.off_payload_a,
            self.off_payload_b,
            self.total_bytes,
            self.k_max_actual,
            self.reserved,
        )

    @classmethod
    def unpack(cls, buf: bytes | bytearray | memoryview) -> "KilnSlabHeader":
        if len(buf) < HEADER_BYTES:
            raise ValueError(f"Buffer too small for KilnSlabHeader: {len(buf)} < {HEADER_BYTES}")
        (
            magic,
            version,
            wf_raw,
            flags,
            num_tokens,
            total_entries,
            vocab_size,
            temperature,
            batch_id,
            off_row_offsets,
            off_residuals,
            off_payload_a,
            off_payload_b,
            total_bytes,
            k_max_actual,
            reserved,
        ) = _HEADER_STRUCT.unpack_from(buf, 0)
        if magic != KILN_MAGIC:
            raise ValueError(f"Invalid kiln slab magic: {magic!r}")
        if version != KILN_VERSION:
            raise ValueError(f"Unsupported kiln slab version: {version}")
        return cls(
            wire_format=WireFormat(wf_raw),
            num_tokens=num_tokens,
            total_entries=total_entries,
            vocab_size=vocab_size,
            temperature=temperature,
            batch_id=batch_id,
            off_row_offsets=off_row_offsets,
            off_residuals=off_residuals,
            off_payload_a=off_payload_a,
            off_payload_b=off_payload_b,
            total_bytes=total_bytes,
            k_max_actual=k_max_actual,
            flags=flags,
            version=version,
            reserved=reserved,
        )
