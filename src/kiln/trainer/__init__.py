"""Trainer integration, backbone hooks, and async teacher worker."""

from kiln.trainer.compat import (
    CompatibilityReport,
    verify_model_pair_compatibility,
    verify_tokenizer_compatibility,
)
from kiln.trainer.hooks import (
    compact_supervised_positions,
    extract_backbone_hidden_states,
    get_backbone,
    get_lm_head,
)
from kiln.trainer.trl_trainer import (
    HAS_TRANSFORMERS,
    KilnDistillationEngine,
    KilnDistillationTrainer,
    build_default_transport,
)
from kiln.trainer.worker import AsyncTeacherWorker, TeacherJob

__all__ = [
    "AsyncTeacherWorker",
    "CompatibilityReport",
    "HAS_TRANSFORMERS",
    "KilnDistillationEngine",
    "KilnDistillationTrainer",
    "TeacherJob",
    "build_default_transport",
    "compact_supervised_positions",
    "extract_backbone_hidden_states",
    "get_backbone",
    "get_lm_head",
    "verify_model_pair_compatibility",
    "verify_tokenizer_compatibility",
]
