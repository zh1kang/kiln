"""Lightweight GPU/CPU timing and memory profiling utilities."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

import torch


@dataclass
class StepProfile:
    elapsed_ms: float = 0.0
    peak_mem_bytes: int = 0
    allocated_delta_bytes: int = 0


@contextmanager
def profile_cuda_or_cpu(device: torch.device | str = "cpu") -> Iterator[StepProfile]:
    """Measure wall/CUDA-event latency and peak VRAM for a code block."""
    dev = torch.device(device)
    prof = StepProfile()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        mem_before = torch.cuda.memory_allocated(dev)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        yield prof
        end.record()
        torch.cuda.synchronize(dev)
        prof.elapsed_ms = float(start.elapsed_time(end))
        prof.peak_mem_bytes = int(torch.cuda.max_memory_allocated(dev))
        prof.allocated_delta_bytes = int(torch.cuda.memory_allocated(dev) - mem_before)
    else:
        t0 = time.perf_counter()
        yield prof
        if dev.type == "mps":
            torch.mps.synchronize()
        prof.elapsed_ms = (time.perf_counter() - t0) * 1e3


@dataclass
class RollingStats:
    """Simple online Welford/rolling summary for telemetry reporting."""

    count: int = 0
    total: float = 0.0
    max_val: float = 0.0
    samples: list[float] = field(default_factory=list)

    def add(self, value: float, keep_samples: bool = False) -> None:
        self.count += 1
        self.total += value
        if value > self.max_val:
            self.max_val = value
        if keep_samples:
            self.samples.append(value)

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count > 0 else 0.0
