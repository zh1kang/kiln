"""Multi-node ZeroMQ raw-slab transport (optional dependency: pyzmq)."""

from __future__ import annotations

import time
from typing import Optional

import torch

from kiln.format.header import HEADER_BYTES, KilnSlabHeader
from kiln.format.slab import KilnSparseBatch
from kiln.transport.base import TransportChannel

try:
    import zmq

    HAS_ZMQ = True
except ImportError:
    HAS_ZMQ = False
    zmq = None


class ZmqSlabTransport(TransportChannel):
    """PUSH/PULL ZeroMQ transport sending contiguous flat slabs with zero serialization."""

    def __init__(
        self,
        endpoint: str,
        role: str,  # "producer" | "consumer"
        bind: bool = True,
        hwm: int = 8,
        consumer_device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if not HAS_ZMQ:
            raise ImportError("pyzmq is required for ZmqSlabTransport (`pip install pyzmq`).")
        self.endpoint = endpoint
        self.role = role
        self.consumer_device = torch.device(consumer_device)
        self._ctx = zmq.Context.instance()
        sock_type = zmq.PUSH if role == "producer" else zmq.PULL
        self._sock = self._ctx.socket(sock_type)
        self._sock.set_hwm(hwm)
        if bind:
            self._sock.bind(endpoint)
        else:
            self._sock.connect(endpoint)
        self._closed = False

    def put(self, batch: KilnSparseBatch, timeout: Optional[float] = None) -> None:
        if self._closed:
            raise RuntimeError("ZmqSlabTransport is closed.")
        t0 = time.perf_counter()
        raw = memoryview(batch.valid_slab_bytes().detach().cpu().numpy())
        self._sock.send(raw, copy=False)
        self.telemetry.transfer_ms.add((time.perf_counter() - t0) * 1e3)
        self.telemetry.batches_sent += 1
        self.telemetry.bytes_transferred += batch.valid_bytes

    def get(self, timeout: Optional[float] = None) -> Optional[KilnSparseBatch]:
        if timeout is not None:
            if not self._sock.poll(int(timeout * 1000)):
                raise TimeoutError("Timed out waiting for ZMQ kiln slab.")
        t0 = time.perf_counter()
        payload = self._sock.recv()
        self.telemetry.consumer_wait_ms.add((time.perf_counter() - t0) * 1e3)
        if len(payload) == 0:
            return None
        header = KilnSlabHeader.unpack(payload[:HEADER_BYTES])
        slab = torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(self.consumer_device)
        self.telemetry.batches_received += 1
        return KilnSparseBatch.from_slab(slab, header=header)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self.role == "producer":
                try:
                    self._sock.send(b"", flags=zmq.NOBLOCK)
                except Exception:
                    pass
            self._sock.close(linger=0)
