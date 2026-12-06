"""Tokenizer and model-pair compatibility verification for knowledge distillation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CompatibilityReport:
    compatible: bool
    student_vocab_size: int
    teacher_vocab_size: int
    vocab_hash_match: bool
    special_tokens_match: bool
    student_tied_embeddings: bool
    teacher_tied_embeddings: bool
    warnings: tuple[str, ...] = ()


def _vocab_sha256(tokenizer: Any) -> str:
    vocab = tokenizer.get_vocab()
    canonical = json.dumps(sorted(vocab.items(), key=lambda kv: kv[1]), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_tokenizer_compatibility(
    student_tokenizer: Any,
    teacher_tokenizer: Any,
    strict: bool = True,
) -> CompatibilityReport:
    """Verify that student and teacher tokenizers share identical token IDs & vocab."""
    s_vocab = student_tokenizer.get_vocab()
    t_vocab = teacher_tokenizer.get_vocab()
    s_len = len(s_vocab)
    t_len = len(t_vocab)

    hash_match = _vocab_sha256(student_tokenizer) == _vocab_sha256(teacher_tokenizer)
    special_attrs = ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id")
    special_match = all(
        getattr(student_tokenizer, a, None) == getattr(teacher_tokenizer, a, None)
        for a in special_attrs
    )

    warnings: list[str] = []
    if s_len != t_len:
        warnings.append(f"Tokenizer vocab sizes differ: student={s_len}, teacher={t_len}")
    if not hash_match:
        warnings.append("Tokenizer token->ID mappings differ.")
    if not special_match:
        warnings.append("Special token IDs (bos/eos/pad/unk) differ between tokenizers.")

    compatible = (s_len == t_len) and hash_match
    if strict and not compatible:
        raise ValueError("Incompatible teacher/student tokenizers: " + "; ".join(warnings))

    return CompatibilityReport(
        compatible=compatible,
        student_vocab_size=s_len,
        teacher_vocab_size=t_len,
        vocab_hash_match=hash_match,
        special_tokens_match=special_match,
        student_tied_embeddings=False,
        teacher_tied_embeddings=False,
        warnings=tuple(warnings),
    )


def verify_model_pair_compatibility(
    student_model: Any,
    teacher_model: Any,
    strict: bool = True,
) -> CompatibilityReport:
    """Verify student & teacher LM-head output vocab sizes and inspect weight tying."""
    s_lm = student_model.get_output_embeddings()
    t_lm = teacher_model.get_output_embeddings()
    s_v = int(s_lm.weight.shape[0])
    t_v = int(t_lm.weight.shape[0])

    s_in = student_model.get_input_embeddings()
    t_in = teacher_model.get_input_embeddings()
    s_tied = s_in is not None and (s_in.weight.data_ptr() == s_lm.weight.data_ptr())
    t_tied = t_in is not None and (t_in.weight.data_ptr() == t_lm.weight.data_ptr())

    warnings: list[str] = []
    if s_v != t_v:
        warnings.append(f"LM head vocab mismatch: student={s_v}, teacher={t_v}")
    if strict and s_v != t_v:
        raise ValueError("; ".join(warnings))

    return CompatibilityReport(
        compatible=(s_v == t_v),
        student_vocab_size=s_v,
        teacher_vocab_size=t_v,
        vocab_hash_match=True,
        special_tokens_match=True,
        student_tied_embeddings=s_tied,
        teacher_tied_embeddings=t_tied,
        warnings=tuple(warnings),
    )
