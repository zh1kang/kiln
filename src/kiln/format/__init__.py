"""Binary slab format and bit-packed codecs for kiln."""

from kiln.format.codec_u32 import (
    decode_u14_prob,
    encode_u14_prob,
    pack_u32_entries,
    unpack_u32_entries,
)
from kiln.format.header import KILN_MAGIC, KILN_VERSION, KilnSlabHeader
from kiln.format.slab import KilnSparseBatch, compute_slab_layout

__all__ = [
    "KILN_MAGIC",
    "KILN_VERSION",
    "KilnSlabHeader",
    "KilnSparseBatch",
    "compute_slab_layout",
    "decode_u14_prob",
    "encode_u14_prob",
    "pack_u32_entries",
    "unpack_u32_entries",
]
