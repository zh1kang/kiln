"""End-to-end tests for KilnDistillationEngine, tied weights, async worker, and tokenizer compat."""

from __future__ import annotations

import pytest
import torch

from kiln.config import KilnConfig
from kiln.trainer import (
    KilnDistillationEngine,
    verify_model_pair_compatibility,
    verify_tokenizer_compatibility,
)
from kiln.types import AllocatorPolicy, Divergence, WireFormat
from tests.conftest import TinyCausalLM


class _MockTokenizer:
    def __init__(self, vocab: dict[str, int], eos_token_id: int = 2) -> None:
        self._vocab = vocab
        self.bos_token_id = 1
        self.eos_token_id = eos_token_id
        self.pad_token_id = 0
        self.unk_token_id = 3

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)


def test_tokenizer_and_model_compatibility_checks() -> None:
    v1 = {f"tok_{i}": i for i in range(64)}
    v2 = {f"tok_{i}": i for i in range(64)}
    v_bad = {f"tok_{i}": (i + 1) % 64 for i in range(64)}

    rep = verify_tokenizer_compatibility(_MockTokenizer(v1), _MockTokenizer(v2), strict=True)
    assert rep.compatible and rep.vocab_hash_match and rep.special_tokens_match

    with pytest.raises(ValueError, match="Incompatible"):
        verify_tokenizer_compatibility(_MockTokenizer(v1), _MockTokenizer(v_bad), strict=True)

    s = TinyCausalLM(vocab_size=128, hidden_size=32, tie_weights=True)
    t = TinyCausalLM(vocab_size=128, hidden_size=48, tie_weights=False)
    mrep = verify_model_pair_compatibility(s, t, strict=True)
    assert mrep.compatible and mrep.student_tied_embeddings and not mrep.teacher_tied_embeddings


@pytest.mark.parametrize("wf", [WireFormat.V1_SOA_I32_F16, WireFormat.V2_PACKED_U32])
@pytest.mark.parametrize("divergence", [Divergence.FORWARD_KL, Divergence.JSD])
def test_e2e_distillation_decreases_loss_with_tied_weights_and_async_worker(
    wf: WireFormat,
    divergence: Divergence,
) -> None:
    torch.manual_seed(7)
    vocab_size = 256
    student = TinyCausalLM(vocab_size=vocab_size, hidden_size=32, tie_weights=True)
    teacher = TinyCausalLM(vocab_size=vocab_size, hidden_size=48, tie_weights=True)

    # Confirm student lm_head is NEVER called during distillation (zero dense [B, T, V] logits!)
    lm_head_called = False
    orig_lm_fwd = student.lm_head.forward

    def _forbid_lm_head(*args, **kwargs):
        nonlocal lm_head_called
        lm_head_called = True
        return orig_lm_fwd(*args, **kwargs)

    student.lm_head.forward = _forbid_lm_head  # type: ignore[method-assign]

    cfg = KilnConfig(
        avg_k=16,
        k_min=2,
        k_max=64,
        allocator=AllocatorPolicy.KL_GREEDY,
        divergence=divergence,
        wire_format=wf,
        temperature=1.2,
        ce_alpha=0.1,
        queue_depth=2,
    )
    engine = KilnDistillationEngine(student, teacher, cfg, student_device="cpu", teacher_device="cpu")
    opt = torch.optim.AdamW(student.parameters(), lr=3e-2)

    # Fixed batch repeated over 12 steps -> student must rapidly reduce KL to teacher
    input_ids = torch.randint(0, vocab_size, (4, 16))
    labels = input_ids.clone()
    labels[:, :4] = -100  # mask prompt tokens
    batches = [{"input_ids": input_ids, "labels": labels} for _ in range(12)]

    losses: list[float] = []
    for batch, slab in engine.iter_async_prefetched(iter(batches), max_tokens_per_batch=64):
        opt.zero_grad()
        loss = engine.compute_distillation_loss(
            input_ids=batch["input_ids"],
            labels=batch["labels"],
            sparse_batch=slab,
        )
        loss.backward()
        assert student.embed.weight.grad is not None  # tied weight receives gradient!
        opt.step()
        losses.append(float(loss.item()))

    assert not lm_head_called, "Student lm_head.forward() must never be called (avoid dense logits!)"
    assert len(losses) == 12
    assert losses[-1] < losses[0] * 0.65, f"Loss did not decrease sufficiently: {losses[0]:.4f} -> {losses[-1]:.4f}"
