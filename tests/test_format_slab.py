"""Tests for 64B header ABI, 64B-aligned flat slabs, zero-copy views, and V2 u14 e5m9 codec."""

from __future__ import annotations

import pytest
import torch

from kiln.config import HEADER_BYTES, SLAB_ALIGNMENT, KilnConfig
from kiln.format import (
    KilnSlabHeader,
    KilnSparseBatch,
    decode_u14_prob,
    encode_u14_prob,
    pack_u32_entries,
    unpack_u32_entries,
)
from kiln.types import WireFormat


def test_header_roundtrip() -> None:
    hdr = KilnSlabHeader(
        wire_format=WireFormat.V1_SOA_I32_F16,
        num_tokens=8192,
        total_entries=262144,
        vocab_size=151936,
        temperature=1.5,
        batch_id=9876543210,
        off_row_offsets=64,
        off_residuals=32896,
        off_payload_a=65664,
        off_payload_b=1114240,
        total_bytes=1638528,
        k_max_actual=256,
        flags=3,
    )
    raw = hdr.pack()
    assert len(raw) == HEADER_BYTES == 64
    unpacked = KilnSlabHeader.unpack(raw)
    assert unpacked == hdr


def test_u14_e5m9_codec_accuracy_and_boundaries() -> None:
    # Span entire sub-1.0 dynamic range from 1e-9 to 1.0 plus exact 0 and 1
    probs = torch.cat(
        [
            torch.tensor([0.0, 1e-12, 1e-9, 1e-7, 1e-5, 1e-3, 0.25, 0.5, 0.75, 0.999, 1.0]),
            torch.logspace(-8.5, 0.0, 2000),
        ]
    )
    u14 = encode_u14_prob(probs)
    assert (u14 >= 0).all() and (u14 <= 0x3FFF).all()
    dec = decode_u14_prob(u14)

    assert dec[0].item() == 0.0
    assert dec[10].item() == 1.0

    # For all representable normals >= 2^-29, relative error <= 0.25% (half-ULP of 9-bit mantissa ~0.1%)
    normal = probs >= 2e-9
    rel_err = ((dec[normal] - probs[normal]).abs() / probs[normal]).max().item()
    assert rel_err < 2.5e-3, f"u14 max relative error too high: {rel_err}"


def test_pack_unpack_u32_covers_qwen3_vocab() -> None:
    # Include IDs >= 131072 (where bit 31 is set in signed int32!)
    ids = torch.tensor([0, 1, 42, 65535, 131071, 131072, 151935, 262143], dtype=torch.int32)
    probs = torch.tensor([1.0, 0.5, 0.125, 1e-3, 1e-5, 1e-7, 0.03125, 0.0], dtype=torch.float32)

    packed = pack_u32_entries(ids, probs)
    out_ids, out_probs = unpack_u32_entries(packed)

    assert torch.equal(out_ids, ids)
    assert torch.allclose(out_probs, probs, rtol=2.5e-3, atol=1e-9)


@pytest.mark.parametrize("wf", [WireFormat.V1_SOA_I32_F16, WireFormat.V2_PACKED_U32])
def test_slab_zero_copy_alignment_and_roundtrip(wf: WireFormat) -> None:
    batch = KilnSparseBatch.allocate(
        num_tokens=17,
        max_entries=123,
        vocab_size=151936,
        wire_format=wf,
        temperature=2.0,
        batch_id=7,
        k_max_actual=32,
    )
    hdr = batch.header
    assert hdr.off_row_offsets % SLAB_ALIGNMENT == 0
    assert hdr.off_residuals % SLAB_ALIGNMENT == 0
    assert hdr.off_payload_a % SLAB_ALIGNMENT == 0
    if wf is WireFormat.V1_SOA_I32_F16:
        assert hdr.off_payload_b % SLAB_ALIGNMENT == 0

    # Verify zero-copy: mutating view mutates underlying slab bytes directly
    batch.row_offsets[0] = 0
    batch.row_offsets[1] = 5
    batch.residual_mass[0] = 0.25

    reloaded = KilnSparseBatch.from_slab(batch.valid_slab_bytes().clone())
    assert reloaded.header == batch.header
    assert reloaded.row_offsets[1].item() == 5
    assert reloaded.residual_mass[0].item() == pytest.approx(0.25)


def test_payload_size_matches_spec_numbers() -> None:
    # Spec check: N=29,696, avg_k=32 -> ~5.94 MB in V1 (1500x smaller than 8.91 GB dense BF16)
    cfg_v1 = KilnConfig(avg_k=32, wire_format=WireFormat.V1_SOA_I32_F16)
    cfg_v2 = KilnConfig(avg_k=32, wire_format=WireFormat.V2_PACKED_U32)
    n = 29696
    v = 150000
    dense_bytes = n * v * 2
    v1_bytes = KilnSparseBatch.max_slab_bytes(n, cfg_v1.entry_budget_for_tokens(n), WireFormat.V1_SOA_I32_F16)
    v2_bytes = KilnSparseBatch.max_slab_bytes(n, cfg_v2.entry_budget_for_tokens(n), WireFormat.V2_PACKED_U32)

    assert dense_bytes / v1_bytes > 1490.0
    assert dense_bytes / v2_bytes > 2200.0
    assert v2_bytes < 0.70 * v1_bytes
