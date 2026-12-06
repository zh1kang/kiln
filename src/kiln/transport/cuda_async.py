"""Direct GPU-to-GPU (NVLink / PCIe P2P) async ring buffer with zero host bounce."""

from __future__ import annotations

import queue
import time
from typing import Optional

import torch

from kiln.format.header import KilnSlabHeader
from kiln.format.slab import KilnSparseBatch
from kiln.transport.base import TransportChannel

_STOP_SENTINEL = object()


class CudaP2PRingBufferTransport(TransportChannel):
    """Zero-host-bounce GPU-to-GPU ring buffer for multi-GPU single-node distillation.

    Pre-allocates Q slabs directly on `consumer_device`. Producer copies directly via
    `cudaMemcpyPeerAsync` on a dedicated transfer stream, and consumer waits on a GPU
    `cudaEvent` with zero host synchronization on the hot path.
    """

    def __init__(
        self,
        max_slab_bytes: int,
        producer_device: torch.device | str,
        consumer_device: torch.device | str,
        queue_depth: int = 4,
    ) -> None:
        super().__init__()
        self.max_slab_bytes = int(max_slab_bytes)
        self.producer_device = torch.device(producer_device)
        self.consumer_device = torch.device(consumer_device)
        self.queue_depth = int(queue_depth)

        if self.producer_device.type != "cuda" or self.consumer_device.type != "cuda":
            raise ValueError("CudaP2PRingBufferTransport requires CUDA devices.")

        self._gpu_slots: list[torch.Tensor] = [
            torch.empty(self.max_slab_bytes, dtype=torch.uint8, device=self.consumer_device)
            for _ in range(self.queue_depth)
        ]
        self._free_q: queue.Queue[int] = queue.Queue(maxsize=self.queue_depth)
        for idx in range(self.queue_depth):
            self._free_q.put(idx)
        self._ready_q: queue.Queue = queue.Queue(maxsize=self.queue_depth + 1)
        self._xfer_stream = torch.cuda.Stream(device=self.producer_device)
        self._closed = False
        self._active_slot: Optional[int] = None

    @staticmethod
    def supports_p2p(src: torch.device | str, dst: torch.device | str) -> bool:
        d_src, d_dst = torch.device(src), torch.device(dst)
        if d_src.type != "cuda" or d_dst.type != "cuda":
            return False
        if d_src == d_dst:
            return True
        return bool(torch.cuda.can_device_access_peer(d_src, d_dst))

    def put(self, batch: KilnSparseBatch, timeout: Optional[float] = None) -> None:
        if self._closed:
            raise RuntimeError("Cannot put() into a closed CudaP2PRingBufferTransport.")
        t0 = time.perf_counter()
        slot_idx = self._free_q.get(timeout=timeout)
        self.telemetry.producer_wait_ms.add((time.perf_counter() - t0) * 1e3)

        nbytes = batch.valid_bytes
        if self._gpu_slots[slot_idx].numel() < nbytes:
            self._gpu_slots[slot_idx] = torch.empty(
                nbytes, dtype=torch.uint8, device=self.consumer_device
            )

        dst_slot = self._gpu_slots[slot_idx]
        t_x0 = time.perf_counter()

        prod_stream = torch.cuda.current_stream(batch.device)
        prod_ev = torch.cuda.Event()
        prod_ev.record(prod_stream)
        with torch.cuda.stream(self._xfer_stream):
            self._xfer_stream.wait_event(prod_ev)
            dst_slot[:nbytes].copy_(batch.slab[:nbytes], non_blocking=True)
            xfer_ev = torch.cuda.Event()
            xfer_ev.record(self._xfer_stream)

        self.telemetry.transfer_ms.add((time.perf_counter() - t_x0) * 1e3)
        self.telemetry.batches_sent += 1
        self.telemetry.bytes_transferred += nbytes
        self._ready_q.put((slot_idx, batch.header, xfer_ev))

    def get(self, timeout: Optional[float] = None) -> Optional[KilnSparseBatch]:
        # Release previously active slot once consumer requests next batch
        if self._active_slot is not None:
            done_ev = torch.cuda.Event()
            done_ev.record(torch.cuda.current_stream(self.consumer_device))
            done_ev.synchronize()
            self._free_q.put(self._active_slot)
            self._active_slot = None

        t0 = time.perf_counter()
        item = self._ready_q.get(timeout=timeout)
        self.telemetry.consumer_wait_ms.add((time.perf_counter() - t0) * 1e3)
        if item is _STOP_SENTINEL:
            return None

        slot_idx: int
        header: KilnSlabHeader
        slot_idx, header, xfer_ev = item
        torch.cuda.current_stream(self.consumer_device).wait_event(xfer_ev)

        self._active_slot = slot_idx
        self.telemetry.batches_received += 1
        return KilnSparseBatch.from_slab(self._gpu_slots[slot_idx], header=header)

    def close(self) -> None:
        if self._active_slot is not None:
            self._free_q.put(self._active_slot)
            self._active_slot = None
        if not self._closed:
            self._closed = True
            self._ready_q.put(_STOP_SENTINEL)
