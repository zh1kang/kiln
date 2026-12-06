"""Hugging Face / TRL-compatible distillation trainer and lightweight training loop."""

from __future__ import annotations

from typing import Any, Iterator, Optional

import torch
import torch.nn as nn

from kiln.config import KilnConfig, compute_slab_bytes
from kiln.encoder.teacher_scorer import KilnEncoder
from kiln.format.slab import KilnSparseBatch
from kiln.loss.functional import kiln_sparse_kl_loss
from kiln.trainer.compat import verify_model_pair_compatibility
from kiln.trainer.hooks import compact_supervised_positions, extract_backbone_hidden_states, get_lm_head
from kiln.trainer.worker import AsyncTeacherWorker, TeacherJob
from kiln.transport.base import TransportChannel
from kiln.transport.cuda_async import CudaP2PRingBufferTransport
from kiln.transport.ring_buffer import PinnedRingBufferTransport
from kiln.types import TransportKind

import importlib.util

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


def build_default_transport(
    config: KilnConfig,
    max_tokens_per_batch: int,
    teacher_device: torch.device | str,
    student_device: torch.device | str,
) -> TransportChannel:
    """Select the fastest supported TransportChannel for the configured topology."""
    max_entries = config.entry_budget_for_tokens(max_tokens_per_batch)
    max_bytes = compute_slab_bytes(max_tokens_per_batch, max_entries, config.wire_format)
    t_dev, s_dev = torch.device(teacher_device), torch.device(student_device)

    if config.transport is TransportKind.P2P and CudaP2PRingBufferTransport.supports_p2p(t_dev, s_dev):
        return CudaP2PRingBufferTransport(
            max_slab_bytes=max_bytes,
            producer_device=t_dev,
            consumer_device=s_dev,
            queue_depth=config.queue_depth,
        )
    return PinnedRingBufferTransport(
        max_slab_bytes=max_bytes,
        queue_depth=config.queue_depth,
        consumer_device=s_dev,
        producer_device=t_dev,
    )


class KilnDistillationEngine:
    """Framework-agnostic distillation step engine (used by both standalone loop & HF/TRL Trainer).

    Executes student backbone -> supervised token compaction -> fused chunked kiln loss
    WITHOUT ever materializing dense `[B, T, V]` student or teacher logits.
    """

    def __init__(
        self,
        student_model: nn.Module,
        teacher_model: Optional[nn.Module],
        config: KilnConfig,
        student_device: Optional[torch.device | str] = None,
        teacher_device: Optional[torch.device | str] = None,
        verify_compat: bool = True,
    ) -> None:
        self.student_model = student_model
        self.teacher_model = teacher_model
        self.config = config
        self.student_device = (
            torch.device(student_device)
            if student_device is not None
            else next(student_model.parameters()).device
        )
        self.teacher_device = (
            torch.device(teacher_device)
            if teacher_device is not None
            else (next(teacher_model.parameters()).device if teacher_model is not None else self.student_device)
        )
        self.encoder = KilnEncoder(config)
        self._step_counter = 0

        if teacher_model is not None:
            teacher_model.eval()
            for p in teacher_model.parameters():
                p.requires_grad_(False)
            if verify_compat:
                verify_model_pair_compatibility(student_model, teacher_model, strict=True)

    @torch.no_grad()
    def score_with_teacher(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        batch_id: Optional[int] = None,
        causal_shift: bool = True,
    ) -> KilnSparseBatch:
        """Synchronously score one batch with the teacher (used for colocated / on-policy steps)."""
        if self.teacher_model is None:
            raise RuntimeError("No teacher_model attached; pass a pre-encoded KilnSparseBatch.")
        inp = input_ids.to(self.teacher_device, non_blocking=True)
        attn = attention_mask.to(self.teacher_device, non_blocking=True) if attention_mask is not None else None
        lbl = labels.to(self.teacher_device, non_blocking=True) if labels is not None else None

        hidden = extract_backbone_hidden_states(self.teacher_model, input_ids=inp, attention_mask=attn)
        h_sup, _ = compact_supervised_positions(
            hidden, labels=lbl, attention_mask=attn, causal_shift=causal_shift
        )
        t_head = get_lm_head(self.teacher_model)
        slab = self.encoder.encode_from_hidden(
            teacher_hidden=h_sup,
            lm_head_weight=t_head.weight,
            lm_head_bias=getattr(t_head, "bias", None),
            batch_id=batch_id,
        )
        return slab.to(self.student_device, non_blocking=True)

    def compute_distillation_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        sparse_batch: Optional[KilnSparseBatch] = None,
        causal_shift: bool = True,
    ) -> torch.Tensor:
        """Compute fused chunked sparse KD loss for one training microbatch."""
        if sparse_batch is None:
            sparse_batch = self.score_with_teacher(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                batch_id=self._step_counter,
                causal_shift=causal_shift,
            )
            self._step_counter += 1

        inp = input_ids.to(self.student_device, non_blocking=True)
        attn = attention_mask.to(self.student_device, non_blocking=True) if attention_mask is not None else None
        lbl = labels.to(self.student_device, non_blocking=True) if labels is not None else None

        s_hidden = extract_backbone_hidden_states(self.student_model, input_ids=inp, attention_mask=attn)
        h_sup, l_sup = compact_supervised_positions(
            s_hidden, labels=lbl, attention_mask=attn, causal_shift=causal_shift
        )
        s_head = get_lm_head(self.student_model)
        return kiln_sparse_kl_loss(
            hidden=h_sup,
            lm_head_weight=s_head.weight,
            lm_head_bias=getattr(s_head, "bias", None),
            sparse_batch=sparse_batch,
            config=self.config,
            labels=l_sup,
        )

    def iter_async_prefetched(
        self,
        dataloader: Iterator[dict[str, torch.Tensor]],
        max_tokens_per_batch: int,
        transport: Optional[TransportChannel] = None,
    ) -> Iterator[tuple[dict[str, torch.Tensor], KilnSparseBatch]]:
        """Yield `(batch, prefetched_sparse_slab)` overlapped with async teacher execution."""
        if self.teacher_model is None:
            raise RuntimeError("iter_async_prefetched requires teacher_model.")

        chan = transport or build_default_transport(
            self.config, max_tokens_per_batch, self.teacher_device, self.student_device
        )
        pending_batches: list[dict[str, torch.Tensor]] = []
        dl_iter = iter(dataloader)
        prefetch_depth = max(1, self.config.queue_depth)
        bid = 0

        with AsyncTeacherWorker(
            teacher_model=self.teacher_model,
            config=self.config,
            transport=chan,
            teacher_device=self.teacher_device,
        ) as worker:
            # Prime pipeline with up to Q batches
            for _ in range(prefetch_depth):
                try:
                    b = next(dl_iter)
                except StopIteration:
                    break
                pending_batches.append(b)
                worker.submit(
                    TeacherJob(
                        batch_id=bid,
                        input_ids=b["input_ids"],
                        attention_mask=b.get("attention_mask"),
                        labels=b.get("labels"),
                    )
                )
                bid += 1

            while pending_batches:
                cur_batch = pending_batches.pop(0)
                slab = worker.receive()
                if slab is None:
                    break

                # Submit next batch immediately to keep teacher GPU busy while student trains!
                try:
                    nxt = next(dl_iter)
                    pending_batches.append(nxt)
                    worker.submit(
                        TeacherJob(
                            batch_id=bid,
                            input_ids=nxt["input_ids"],
                            attention_mask=nxt.get("attention_mask"),
                            labels=nxt.get("labels"),
                        )
                    )
                    bid += 1
                except StopIteration:
                    pass

                yield cur_batch, slab


def build_hf_distillation_trainer_class():
    """Dynamically construct the HF Trainer subclass on first use (keeps import kiln lightweight)."""
    from transformers import Trainer as HFTrainer

    class _KilnHFTrainer(HFTrainer):
        def __init__(
            self,
            *args: Any,
            teacher_model: Optional[nn.Module] = None,
            kiln_config: Optional[KilnConfig] = None,
            teacher_device: Optional[torch.device | str] = None,
            **kwargs: Any,
        ) -> None:
            super().__init__(*args, **kwargs)
            self.kiln_config = kiln_config if kiln_config is not None else KilnConfig()
            self.kiln_engine = KilnDistillationEngine(
                student_model=self.model,
                teacher_model=teacher_model,
                config=self.kiln_config,
                student_device=next(self.model.parameters()).device,
                teacher_device=teacher_device,
            )

        def compute_loss(
            self,
            model: nn.Module,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Optional[int] = None,
        ):
            self.kiln_engine.student_model = model
            loss = self.kiln_engine.compute_distillation_loss(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                labels=inputs.get("labels"),
                sparse_batch=inputs.get("kiln_sparse_batch"),
            )
            if return_outputs:
                return loss, {"loss": loss.detach()}
            return loss

    return _KilnHFTrainer


def KilnDistillationTrainer(*args: Any, **kwargs: Any):
    """Drop-in Hugging Face / TRL Trainer factory for kiln adaptive distillation."""
    if not HAS_TRANSFORMERS:
        raise ImportError(
            "transformers is required for KilnDistillationTrainer "
            "(use KilnDistillationEngine for dependency-free training loops)."
        )
    cls = build_hf_distillation_trainer_class()
    return cls(*args, **kwargs)
