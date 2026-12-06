"""Shared pytest fixtures and synthetic LLM helpers for kiln tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn


def make_heterogeneous_logits(
    n_tokens: int,
    vocab_size: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> torch.Tensor:
    """Generate realistic LLM-like logits with mixed peaked & high-entropy positions."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn((n_tokens, vocab_size), generator=g, dtype=torch.float32)

    # Half the rows are very confident (low entropy), half are uncertain (high entropy)
    for i in range(n_tokens):
        if i % 3 == 0:
            # Very confident: 1-3 dominant tokens
            logits[i, (i * 7) % vocab_size] += 10.0
            logits[i, (i * 7 + 1) % vocab_size] += 6.0
        elif i % 3 == 1:
            # Moderate entropy: ~10-20 plausible tokens
            top = torch.arange(16) + ((i * 13) % max(1, vocab_size - 16))
            logits[i, top] += torch.linspace(5.5, 2.5, 16)
        else:
            # High entropy: ~64 plausible tokens
            k = min(64, vocab_size)
            top = torch.arange(k) + ((i * 19) % max(1, vocab_size - k))
            logits[i, top] += torch.linspace(4.0, 2.5, k)

    return logits.to(device=device, dtype=dtype)


class TinyCausalLM(nn.Module):
    """Minimal HF-like CausalLM with `.model` backbone + `.lm_head` (optional tied weights)."""

    def __init__(
        self,
        vocab_size: int = 512,
        hidden_size: int = 64,
        tie_weights: bool = True,
        with_bias: bool = False,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.norm = nn.LayerNorm(hidden_size)

        class _Backbone(nn.Module):
            def __init__(self, embed, proj, norm):
                super().__init__()
                self.embed = embed
                self.proj = proj
                self.norm = norm

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                x = self.embed(input_ids)
                x = x + self.proj(x)
                return self.norm(x)

        self.model = _Backbone(self.embed, self.proj, self.norm)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=with_bias)
        if tie_weights:
            self.lm_head.weight = self.embed.weight

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None):
        h = self.model(input_ids, attention_mask=attention_mask)
        return self.lm_head(h)


@pytest.fixture
def cpu_device() -> torch.device:
    return torch.device("cpu")


@pytest.fixture
def cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda")
