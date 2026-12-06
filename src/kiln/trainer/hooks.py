"""Backbone hidden-state extraction hooks (zero dense [B, T, V] logit materialization)."""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn


def unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap DDP / FSDP / PEFT wrappers to inspect backbone & lm_head."""
    m = model
    while hasattr(m, "module"):
        m = m.module
    return m


def get_lm_head(model: nn.Module) -> nn.Module:
    """Locate the output LM-head linear module (supports HF CausalLMs, PEFT, and custom models)."""
    m = unwrap_model(model)
    if hasattr(m, "get_output_embeddings"):
        head = m.get_output_embeddings()
        if head is not None:
            return head
    if hasattr(m, "lm_head"):
        return m.lm_head
    if hasattr(m, "base_model") and hasattr(m.base_model, "model") and hasattr(m.base_model.model, "lm_head"):
        return m.base_model.model.lm_head
    raise AttributeError(f"Could not locate lm_head on model of type {type(model).__name__}")


def get_backbone(model: nn.Module) -> nn.Module:
    """Locate the transformer trunk BEFORE lm_head (Qwen2/Qwen3/Llama/GPT/PEFT)."""
    m = unwrap_model(model)
    # PEFT PeftModelForCausalLM -> m.base_model.model.model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        inner = m.base_model.model
        if hasattr(inner, "model"):
            return inner.model
        if hasattr(inner, "transformer"):
            return inner.transformer
    if hasattr(m, "model"):
        return m.model
    if hasattr(m, "transformer"):
        return m.transformer
    if hasattr(m, "backbone"):
        return m.backbone
    raise AttributeError(
        f"Could not locate transformer backbone before lm_head on {type(model).__name__}"
    )


def extract_backbone_hidden_states(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Run ONLY the transformer trunk to get `[B, T, D]` hidden states without calling `lm_head`."""
    backbone = get_backbone(model)
    call_kwargs: dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        call_kwargs["attention_mask"] = attention_mask
    # Pass use_cache=False for HF backbones that support it
    try:
        out = backbone(**call_kwargs, use_cache=False, **kwargs)
    except TypeError:
        out = backbone(**call_kwargs, **kwargs)

    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    if isinstance(out, (tuple, list)):
        return out[0]
    raise TypeError(f"Unexpected backbone output type: {type(out).__name__}")


def compact_supervised_positions(
    hidden: torch.Tensor,            # [B, T, D]
    labels: Optional[torch.Tensor] = None,  # [B, T] (with -100 ignored)
    attention_mask: Optional[torch.Tensor] = None,  # [B, T]
    causal_shift: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply causal next-token shift and compact to ONLY supervised token positions `[N_sup, D]`.

    Eliminates wasted teacher/student LM-head FLOPs and byte-budget on prompt & padding tokens!
    """
    if causal_shift:
        h_shift = hidden[:, :-1, :]
        if labels is not None:
            l_shift = labels[:, 1:]
            mask = l_shift != -100
            h_sup = h_shift[mask]
            l_sup = l_shift[mask]
            return h_sup.contiguous(), l_sup.contiguous()
        if attention_mask is not None:
            mask = attention_mask[:, 1:].bool()
            return h_shift[mask].contiguous(), None
        return h_shift.reshape(-1, h_shift.shape[-1]).contiguous(), None

    # Non-shifted (e.g., already-aligned sequence positions)
    if labels is not None:
        mask = labels != -100
        return hidden[mask].contiguous(), labels[mask].contiguous()
    if attention_mask is not None:
        mask = attention_mask.bool()
        return hidden[mask].contiguous(), None
    return hidden.reshape(-1, hidden.shape[-1]).contiguous(), None
