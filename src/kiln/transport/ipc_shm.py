"""Zero-copy POSIX shared-memory ring buffer for multi-process same-node distillation."""

from __future__ import annotations

import multiprocessing as mp
import time
from multiprocessing import shared_memory
from typing import Optional

import numpy as np
import torch

from kiln.format.header import HEADER_BYTES, KilnSlabHeader
from kiln.format.slab import KilnSparseBatch
from kiln.transport.base import TransportChannel


class ShmIpcTransport(TransportChannel):
    """Bounded multi-process ring buffer backed by a single POSIX SharedMemory region.

    Producer writes flat slab bytes directly into slot `idx` of shared memory and sends
    only `(slot_idx, valid_bytes)` over `ready_q`. Consumer reads zero-copy via numpy/torch
    buffer view, copies to target device, and returns `slot_idx` to `free_q`.
    """

    def __init__(
        self,
        max_slab_bytes: int,
        queue_depth: int = 4,
        consumer_device: torch.device | str = "cpu",
        shm_name: Optional[str] = None,
        free_q: Optional[mp.Queue] = None,
        ready_q: Optional[mp.Queue] = None,
        create: bool = True,
    ) -> None:
        super().__init__()
        self.max_slab_bytes = int(max_slab_bytes)
        self.queue_depth = int(queue_depth)
        self.consumer_device = torch.device(consumer_device)
        self._owner = create
        self._closed = False

        total_shm_bytes = self.max_slab_bytes * self.queue_depth
        if create:
            self._shm = shared_memory.SharedMemory(create=True, size=total_shm_bytes, name=shm_name)
            ctx = mp.get_context("spawn")
            self.free_q = free_q if free_q is not None else ctx.Queue(maxsize=self.queue_depth)
            self.ready_q = ready_q if ready_q is not None else ctx.Queue(maxsize=self.queue_depth + 1)
            for idx in range(self.queue_depth):
                self.free_q.put(idx)
        else:
            if shm_name is None or free_q is None or ready_q is None:
                raise ValueError("Attaching to ShmIpcTransport requires shm_name, free_q, ready_q.")
            self._shm = shared_memory.SharedMemory(name=shm_name, create=False)
            self.free_q = free_q
            self.ready_q = ready_q

    @property
    def shm_name(self) -> str:
        return self._shm.name

    def _slot_view(self, slot_idx: int, nbytes: int) -> np.ndarray:
        off = slot_idx * self.max_slab_bytes
        return np.ndarray((nbytes,), dtype=np.uint8, buffer=self._shm.buf, offset=off)

    def put(self, batch: KilnSparseBatch, timeout: Optional[float] = None) -> None:
        if self._closed:
            raise RuntimeError("ShmIpcTransport is closed.")
        nbytes = batch.valid_bytes
        if nbytes > self.max_slab_bytes:
            raise ValueError(f"Slab size {nbytes} exceeds SHM slot capacity {self.max_slab_bytes}")

        t0 = time.perf_counter()
        slot_idx = self.free_q.get(timeout=timeout)
        self.telemetry.producer_wait_ms.add((time.perf_counter() - t0) * 1e3)

        t_x0 = time.perf_counter()
        src_np = batch.valid_slab_bytes().detach().cpu().numpy()
        dst_np = self._slot_view(slot_idx, nbytes)
        np.copyto(dst_np, src_np)
        self.telemetry.transfer_ms.add((time.perf_counter() - t_x0) * 1e3)

        self.telemetry.batches_sent += 1
        self.telemetry.bytes_transferred += nbytes
        self.ready_q.put((slot_idx, nbytes))

    def get(self, timeout: Optional[float] = None) -> Optional[KilnSparseBatch]:
        t0 = time.perf_counter()
        item = self.ready_q.get(timeout=timeout)
        self.telemetry.consumer_wait_ms.add((time.perf_counter() - t0) * 1e3)

        if item is None:
            return None
        slot_idx, nbytes = item
        try:
            view_np = self._slot_view(slot_idx, nbytes)
            header = KilnSlabHeader.unpack(view_np[:HEADER_BYTES].tobytes())
            # Copy out of SHM slot before releasing slot back to producer
            slab_cpu = torch.from_numpy(view_np.copy())
            slab = slab_cpu.to(self.consumer_device, non_blocking=self.consumer_device.type == "cuda")
            batch = KilnSparseBatch.from_slab(slab, header=header)
        finally:
            self.free_q.put(slot_idx)

        self.telemetry.batches_received += 1
        return batch

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self.ready_q.put_nowait(None)
            except Exception:
                pass
            self._shm.close()
            if self._owner:
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass
