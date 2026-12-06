"""Bounded pinned-host ring buffer with backpressure and overlapped D2H/H2D transfers."""

from __future__ import annotations

import queue
import time
from typing import Optional

import torch

from kiln.format.header import KilnSlabHeader
from kiln.format.slab import KilnSparseBatch
from kiln.transport.base import TransportChannel

_STOP_SENTINEL = object()


class PinnedRingBufferTransport(TransportChannel):
    """Pre-allocated bounded ring buffer of Q pinned host slabs.

    - Producer (`put`): acquires a free slot (blocking on backpressure if Q slots are full),
      performs a single async D2H DMA copy of `batch.valid_bytes` on a dedicated CUDA transfer
      stream, records a CUDA event, and pushes `(slot_idx, header, d2h_event)` to `ready_q`.
    - Consumer (`get`): pops the next ready slot, waits on `d2h_event`, asynchronously prefetches
      via H2D onto a double-buffered consumer GPU staging slab (on a dedicated H2D stream),
      returns the slot to `free_q`, and yields a zero-copy `KilnSparseBatch` view.
    - Works identically on CPU/MPS (falls back cleanly to synchronous memcpy without CUDA events).
    """

    def __init__(
        self,
        max_slab_bytes: int,
        queue_depth: int = 4,
        consumer_device: torch.device | str = "cpu",
        producer_device: Optional[torch.device | str] = None,
        pin_memory: bool = True,
    ) -> None:
        super().__init__()
        self.max_slab_bytes = int(max_slab_bytes)
        self.queue_depth = int(queue_depth)
        self.consumer_device = torch.device(consumer_device)
        self.producer_device = (
            torch.device(producer_device) if producer_device is not None else self.consumer_device
        )

        use_pin = pin_memory and torch.cuda.is_available()
        self._host_slots: list[torch.Tensor] = [
            torch.empty(self.max_slab_bytes, dtype=torch.uint8, device="cpu", pin_memory=use_pin)
            for _ in range(self.queue_depth)
        ]

        self._free_q: queue.Queue[int] = queue.Queue(maxsize=self.queue_depth)
        for idx in range(self.queue_depth):
            self._free_q.put(idx)
        self._ready_q: queue.Queue = queue.Queue(maxsize=self.queue_depth + 1)
        self._closed = False

        # Dedicated CUDA streams & double-buffered consumer staging slabs
        self._d2h_stream = (
            torch.cuda.Stream(device=self.producer_device)
            if self.producer_device.type == "cuda"
            else None
        )
        self._h2d_stream = (
            torch.cuda.Stream(device=self.consumer_device)
            if self.consumer_device.type == "cuda"
            else None
        )
        self._consumer_staging: Optional[list[torch.Tensor]] = (
            [
                torch.empty(self.max_slab_bytes, dtype=torch.uint8, device=self.consumer_device)
                for _ in range(2)
            ]
            if self.consumer_device.type == "cuda"
            else None
        )
        self._staging_idx = 0

    def _ensure_slot_capacity(self, slot_idx: int, needed_bytes: int) -> None:
        if self._host_slots[slot_idx].numel() < needed_bytes:
            use_pin = torch.cuda.is_available()
            self._host_slots[slot_idx] = torch.empty(
                needed_bytes, dtype=torch.uint8, device="cpu", pin_memory=use_pin
            )
            self.max_slab_bytes = max(self.max_slab_bytes, needed_bytes)

    def put(self, batch: KilnSparseBatch, timeout: Optional[float] = None) -> None:
        if self._closed:
            raise RuntimeError("Cannot put() into a closed PinnedRingBufferTransport.")

        t_wait0 = time.perf_counter()
        slot_idx = self._free_q.get(timeout=timeout)
        self.telemetry.producer_wait_ms.add((time.perf_counter() - t_wait0) * 1e3)

        nbytes = batch.valid_bytes
        self._ensure_slot_capacity(slot_idx, nbytes)
        host_slot = self._host_slots[slot_idx]

        t_xfer0 = time.perf_counter()
        d2h_event = None
        if batch.device.type == "cuda" and self._d2h_stream is not None:
            # Ensure producer compute finishes before D2H transfer starts
            prod_stream = torch.cuda.current_stream(batch.device)
            ready_ev = torch.cuda.Event()
            ready_ev.record(prod_stream)
            with torch.cuda.stream(self._d2h_stream):
                self._d2h_stream.wait_event(ready_ev)
                host_slot[:nbytes].copy_(batch.slab[:nbytes], non_blocking=True)
                d2h_event = torch.cuda.Event()
                d2h_event.record(self._d2h_stream)
        else:
            host_slot[:nbytes].copy_(batch.slab[:nbytes].detach().cpu(), non_blocking=False)

        self.telemetry.transfer_ms.add((time.perf_counter() - t_xfer0) * 1e3)
        self.telemetry.batches_sent += 1
        self.telemetry.bytes_transferred += nbytes
        self._ready_q.put((slot_idx, batch.header, d2h_event))

    def get(self, timeout: Optional[float] = None) -> Optional[KilnSparseBatch]:
        t_wait0 = time.perf_counter()
        item = self._ready_q.get(timeout=timeout)
        self.telemetry.consumer_wait_ms.add((time.perf_counter() - t_wait0) * 1e3)

        if item is _STOP_SENTINEL:
            return None

        slot_idx: int
        header: KilnSlabHeader
        slot_idx, header, d2h_event = item
        nbytes = header.total_bytes
        host_slot = self._host_slots[slot_idx]

        try:
            if d2h_event is not None:
                d2h_event.synchronize()

            if self.consumer_device.type == "cuda" and self._h2d_stream is not None:
                assert self._consumer_staging is not None
                buf_idx = self._staging_idx
                self._staging_idx ^= 1
                if self._consumer_staging[buf_idx].numel() < nbytes:
                    self._consumer_staging[buf_idx] = torch.empty(
                        nbytes, dtype=torch.uint8, device=self.consumer_device
                    )
                dst_slab = self._consumer_staging[buf_idx]
                with torch.cuda.stream(self._h2d_stream):
                    dst_slab[:nbytes].copy_(host_slot[:nbytes], non_blocking=True)
                    h2d_event = torch.cuda.Event()
                    h2d_event.record(self._h2d_stream)
                # Consumer compute stream waits on GPU event without blocking host CPU!
                torch.cuda.current_stream(self.consumer_device).wait_event(h2d_event)
                # Ensure H2D finishes before returning host_slot to producer
                h2d_event.synchronize()
                out = KilnSparseBatch.from_slab(dst_slab, header=header)
            else:
                out_slab = host_slot[:nbytes].clone().to(self.consumer_device)
                out = KilnSparseBatch.from_slab(out_slab, header=header)
        finally:
            self._free_q.put(slot_idx)

        self.telemetry.batches_received += 1
        return out

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._ready_q.put(_STOP_SENTINEL)
