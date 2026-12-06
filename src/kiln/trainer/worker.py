"""Asynchronous background teacher scoring worker overlapping with student training."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn

from kiln.config import KilnConfig
from kiln.encoder.teacher_scorer import KilnEncoder
from kiln.format.slab import KilnSparseBatch
from kiln.trainer.hooks import compact_supervised_positions, extract_backbone_hidden_states, get_lm_head
from kiln.transport.base import TransportChannel
from kiln.utils.profiling import RollingStats


@dataclass
class TeacherJob:
    batch_id: int
    input_ids: torch.Tensor
    attention_mask: Optional[torch.Tensor] = None
    labels: Optional[torch.Tensor] = None
    causal_shift: bool = True


_WORKER_STOP = object()


class AsyncTeacherWorker:
    """Runs frozen teacher inference + adaptive encoding on a background thread/device.

    - Supports **off-policy** (prefetched training batches) and **on-policy** (student rollouts).
    - Uses a bounded input queue and a bounded `TransportChannel` output ring buffer for
      backpressure without OOM or deadlocks.
    - Propagates any worker exception cleanly to the student thread on next `receive()`.
    """

    def __init__(
        self,
        teacher_model: nn.Module,
        config: KilnConfig,
        transport: TransportChannel,
        teacher_device: torch.device | str,
        input_queue_depth: Optional[int] = None,
    ) -> None:
        self.teacher_model = teacher_model
        self.config = config
        self.transport = transport
        self.teacher_device = torch.device(teacher_device)
        self.encoder = KilnEncoder(config)

        q_depth = input_queue_depth if input_queue_depth is not None else max(2, config.queue_depth)
        self._in_q: queue.Queue = queue.Queue(maxsize=q_depth)
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None
        self._stopped = threading.Event()
        self.teacher_forward_ms = RollingStats()
        self.encode_ms = RollingStats()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self.teacher_model.eval()
        self._stopped.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run_loop, name="kiln-teacher-worker", daemon=True)
        self._thread.start()

    def submit(self, job: TeacherJob, timeout: Optional[float] = 30.0) -> None:
        """Enqueue a batch for asynchronous teacher scoring & adaptive encoding."""
        if self._error is not None:
            raise RuntimeError("Teacher worker failed previously.") from self._error
        self._in_q.put(job, timeout=timeout)

    def receive(self, timeout: Optional[float] = 60.0) -> Optional[KilnSparseBatch]:
        """Receive the next packed sparse slab on the student device."""
        if self._error is not None:
            raise RuntimeError("Teacher worker failed.") from self._error
        batch = self.transport.get(timeout=timeout)
        if self._error is not None:
            raise RuntimeError("Teacher worker failed.") from self._error
        return batch

    def stop(self, join_timeout: float = 10.0) -> None:
        """Gracefully drain/stop the worker and close the transport channel."""
        if not self._stopped.is_set():
            self._stopped.set()
            try:
                self._in_q.put_nowait(_WORKER_STOP)
            except queue.Full:
                pass
        if self._thread is not None:
            self._thread.join(timeout=join_timeout)
        self.transport.close()

    def _run_loop(self) -> None:
        lm_head = get_lm_head(self.teacher_model)
        w_teacher = lm_head.weight
        b_teacher = getattr(lm_head, "bias", None)

        try:
            with torch.no_grad():
                while True:
                    job = self._in_q.get()
                    if job is _WORKER_STOP:
                        break
                    assert isinstance(job, TeacherJob)

                    t0 = time.perf_counter()
                    inp = job.input_ids.to(self.teacher_device, non_blocking=True)
                    attn = (
                        job.attention_mask.to(self.teacher_device, non_blocking=True)
                        if job.attention_mask is not None
                        else None
                    )
                    lbl = (
                        job.labels.to(self.teacher_device, non_blocking=True)
                        if job.labels is not None
                        else None
                    )

                    hidden = extract_backbone_hidden_states(
                        self.teacher_model, input_ids=inp, attention_mask=attn
                    )
                    h_sup, _ = compact_supervised_positions(
                        hidden, labels=lbl, attention_mask=attn, causal_shift=job.causal_shift
                    )
                    if self.teacher_device.type == "cuda":
                        torch.cuda.synchronize(self.teacher_device)
                    t1 = time.perf_counter()
                    self.teacher_forward_ms.add((t1 - t0) * 1e3)

                    slab = self.encoder.encode_from_hidden(
                        teacher_hidden=h_sup,
                        lm_head_weight=w_teacher,
                        lm_head_bias=b_teacher,
                        batch_id=job.batch_id,
                    )
                    if self.teacher_device.type == "cuda":
                        torch.cuda.synchronize(self.teacher_device)
                    t2 = time.perf_counter()
                    self.encode_ms.add((t2 - t1) * 1e3)

                    self.transport.put(slab)
        except BaseException as exc:
            self._error = exc
        finally:
            self.transport.close()

    def __enter__(self) -> "AsyncTeacherWorker":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
