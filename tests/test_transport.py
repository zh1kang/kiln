"""Tests for bounded ring buffer backpressure, POSIX SHM IPC, and mmap DiskSlabCache."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
import torch

from kiln.config import KilnConfig
from kiln.encoder import KilnEncoder
from kiln.format import KilnSparseBatch
from kiln.transport import (
    DiskSlabReader,
    DiskSlabWriter,
    PinnedRingBufferTransport,
    ShmIpcTransport,
)
from kiln.types import WireFormat
from tests.conftest import make_heterogeneous_logits


def _make_slabs(num_batches: int, wf: WireFormat = WireFormat.V1_SOA_I32_F16) -> list[KilnSparseBatch]:
    cfg = KilnConfig(avg_k=12, k_min=2, k_max=32, wire_format=wf)
    enc = KilnEncoder(cfg)
    out = []
    for i in range(num_batches):
        logits = make_heterogeneous_logits(32, 256, seed=100 + i)
        out.append(enc.encode_from_logits(logits, batch_id=i))
    return out


def test_pinned_ring_buffer_async_backpressure_and_exact_roundtrip() -> None:
    slabs = _make_slabs(12, WireFormat.V1_SOA_I32_F16)
    max_b = max(s.valid_bytes for s in slabs)
    chan = PinnedRingBufferTransport(max_slab_bytes=max_b, queue_depth=3, consumer_device="cpu", pin_memory=False)

    received: list[KilnSparseBatch] = []

    def _producer() -> None:
        for s in slabs:
            chan.put(s, timeout=5.0)
        chan.close()

    t = threading.Thread(target=_producer)
    t.start()
    while True:
        # Deliberately slower consumer exercises ring-buffer backpressure
        time.sleep(0.002)
        item = chan.get(timeout=5.0)
        if item is None:
            break
        received.append(item)
    t.join(timeout=5.0)

    assert len(received) == len(slabs)
    for orig, got in zip(slabs, received):
        assert got.header == orig.header
        assert torch.equal(got.valid_slab_bytes(), orig.valid_slab_bytes())
    assert chan.telemetry.batches_sent == 12
    assert chan.telemetry.batches_received == 12


def test_shm_ipc_transport_roundtrip() -> None:
    slabs = _make_slabs(6, WireFormat.V2_PACKED_U32)
    max_b = max(s.valid_bytes for s in slabs) + 64
    with ShmIpcTransport(max_slab_bytes=max_b, queue_depth=2, consumer_device="cpu") as shm:
        def _prod():
            for s in slabs:
                shm.put(s, timeout=5.0)
            shm.ready_q.put(None)

        t = threading.Thread(target=_prod)
        t.start()
        got_list = []
        while True:
            item = shm.get(timeout=5.0)
            if item is None:
                break
            got_list.append(item)
        t.join(timeout=5.0)

    assert len(got_list) == len(slabs)
    for orig, got in zip(slabs, got_list):
        assert got.header == orig.header
        assert torch.equal(got.valid_slab_bytes(), orig.valid_slab_bytes())


def test_disk_slab_cache_mmap_roundtrip(tmp_path: Path) -> None:
    slabs = _make_slabs(5, WireFormat.V1_SOA_I32_F16)
    with DiskSlabWriter(tmp_path, shard_name="train_0") as writer:
        for s in slabs:
            writer.write(s)
        assert writer.count == 5

    with DiskSlabReader(tmp_path, shard_name="train_0", device="cpu") as reader:
        assert len(reader) == 5
        for i, orig in enumerate(slabs):
            got = reader.read_batch_id(orig.header.batch_id)
            assert got.header == orig.header
            assert torch.equal(got.valid_slab_bytes(), orig.valid_slab_bytes())
            got_idx = reader.read_at(i)
            assert got_idx.header.batch_id == orig.header.batch_id
