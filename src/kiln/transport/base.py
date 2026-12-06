"""Base transport abstractions and real-time pipeline telemetry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from kiln.format.slab import KilnSparseBatch
from kiln.utils.profiling import RollingStats


@dataclass
class TransportTelemetry:
    """Tracks bandwidth, queue backpressure, and producer/consumer stalls."""

    batches_sent: int = 0
    batches_received: int = 0
    bytes_transferred: int = 0
    producer_wait_ms: RollingStats = field(default_factory=RollingStats)
    consumer_wait_ms: RollingStats = field(default_factory=RollingStats)
    transfer_ms: RollingStats = field(default_factory=RollingStats)

    def summary(self) -> dict[str, float | int]:
        total_xfer_s = self.transfer_ms.total / 1e3
        gbps = (self.bytes_transferred / 1e9) / total_xfer_s if total_xfer_s > 0 else 0.0
        return {
            "batches_sent": self.batches_sent,
            "batches_received": self.batches_received,
            "bytes_transferred": self.bytes_transferred,
            "avg_bytes_per_batch": (
                self.bytes_transferred / self.batches_sent if self.batches_sent > 0 else 0.0
            ),
            "mean_producer_wait_ms": self.producer_wait_ms.mean,
            "mean_consumer_wait_ms": self.consumer_wait_ms.mean,
            "mean_transfer_ms": self.transfer_ms.mean,
            "effective_gbps": gbps,
        }


class TransportChannel(ABC):
    """Abstract bounded channel moving packed KilnSparseBatch slabs from teacher to student."""

    def __init__(self) -> None:
        self.telemetry = TransportTelemetry()

    @abstractmethod
    def put(self, batch: KilnSparseBatch, timeout: Optional[float] = None) -> None:
        """Send a packed slab (blocks on backpressure if bounded queue is full)."""

    @abstractmethod
    def get(self, timeout: Optional[float] = None) -> Optional[KilnSparseBatch]:
        """Receive the next slab on the consumer device, or None once closed & drained."""

    @abstractmethod
    def close(self) -> None:
        """Signal end-of-stream and release underlying resources."""

    def __enter__(self) -> "TransportChannel":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
