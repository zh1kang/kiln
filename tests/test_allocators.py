"""Tests for exact KL-gain identity, GPU allocators vs CPU oracle, tie-breaking, and slab packing."""

from __future__ import annotations

import pytest
import torch

from kiln.config import KilnConfig
from kiln.encoder import (
    KilnEncoder,
    allocate_k,
    allocate_k_cpu_greedy_oracle,
    compute_exact_kl_marginal_gains,
)
from kiln.types import AllocatorPolicy, WireFormat
from tests.conftest import make_heterogeneous_logits


def _exact_coarsened_kl_distortion(probs_sorted: torch.Tensor, k_per_row: torch.Tensor) -> torch.Tensor:
    """Direct full-vocab D_KL(p || p_tilde^(k)) for mathematical verification."""
    n, v = probs_sorted.shape
    total = 0.0
    for i in range(n):
        k = int(k_per_row[i].item())
        p = probs_sorted[i].to(torch.float64)
        tail = p[k:]
        r = tail.sum()
        if r > 0 and tail.numel() > 0:
            u = r / tail.numel()
            pos = tail > 0
            total += float((tail[pos] * torch.log(tail[pos] / u)).sum().item())
    return torch.tensor(total / n)


def test_kl_marginal_gain_identity_is_exact() -> None:
    """Verify Delta_KL(i, k) == D_KL(p || p_tilde^(k)) - D_KL(p || p_tilde^(k+1)) to machine precision."""
    v = 128
    logits = make_heterogeneous_logits(12, v, seed=7)
    probs = torch.softmax(logits, dim=-1)
    probs_sorted, _ = torch.sort(probs, dim=-1, descending=True)

    k_max = 32
    gains = compute_exact_kl_marginal_gains(probs_sorted[:, :k_max], vocab_size=v)

    for k in range(k_max):
        kl_before = _exact_coarsened_kl_distortion(probs_sorted, torch.full((12,), k))
        kl_after = _exact_coarsened_kl_distortion(probs_sorted, torch.full((12,), k + 1))
        diff = float((kl_before - kl_after).item())
        mean_gain = float(gains[:, k].mean().item())
        assert mean_gain == pytest.approx(diff, rel=1e-4, abs=1e-6)


@pytest.mark.parametrize(
    "policy",
    [
        AllocatorPolicy.KL_GREEDY,
        AllocatorPolicy.MASS_THRESHOLD,
        AllocatorPolicy.NUCLEUS_BUDGET,
        AllocatorPolicy.ENTROPY_PROPORTIONAL,
        AllocatorPolicy.FIXED_TOPK,
    ],
)
def test_all_allocators_respect_exact_budget_and_bounds(policy: AllocatorPolicy) -> None:
    v = 1024
    n = 97  # prime batch size
    logits = make_heterogeneous_logits(n, v, seed=11)
    probs = torch.softmax(logits, dim=-1)
    top_probs, _ = torch.topk(probs, k=64, dim=-1, sorted=True)

    budget = n * 17 + 13
    k = allocate_k(top_probs, vocab_size=v, entry_budget=budget, k_min=4, k_max=64, policy=policy)
    assert k.shape == (n,)
    assert int(k.min().item()) >= 4
    assert int(k.max().item()) <= 64
    assert int(k.sum().item()) == budget


def test_kl_greedy_matches_cpu_heap_oracle_and_beats_fixed_topk() -> None:
    v = 512
    n = 64
    logits = make_heterogeneous_logits(n, v, seed=19)
    probs = torch.softmax(logits, dim=-1)
    probs_sorted, _ = torch.sort(probs, dim=-1, descending=True)
    top_probs = probs_sorted[:, :96]
    budget = n * 16

    k_gpu_style = allocate_k(top_probs, v, budget, k_min=2, k_max=96, policy=AllocatorPolicy.KL_GREEDY)
    k_oracle = allocate_k_cpu_greedy_oracle(top_probs, v, budget, k_min=2, k_max=96, policy=AllocatorPolicy.KL_GREEDY)
    k_fixed = allocate_k(top_probs, v, budget, k_min=2, k_max=96, policy=AllocatorPolicy.FIXED_TOPK)

    kl_ours = _exact_coarsened_kl_distortion(probs_sorted, k_gpu_style).item()
    kl_oracle = _exact_coarsened_kl_distortion(probs_sorted, k_oracle).item()
    kl_fixed = _exact_coarsened_kl_distortion(probs_sorted, k_fixed).item()

    assert abs(kl_ours - kl_oracle) < 1e-4, f"Allocator {kl_ours} diverged from oracle {kl_oracle}"
    assert kl_ours < kl_fixed * 0.75, f"Adaptive kl_greedy ({kl_ours}) should strongly beat fixed_topk ({kl_fixed})"


def test_adversarial_exact_ties_never_overflow_budget() -> None:
    # Every single entry has identical probability -> maximal tie-breaking stress test
    n, k_max, v = 33, 16, 256
    top_probs = torch.full((n, k_max), 1.0 / v, dtype=torch.float32)
    budget = n * 7 + 5
    for pol in (AllocatorPolicy.KL_GREEDY, AllocatorPolicy.MASS_THRESHOLD, AllocatorPolicy.NUCLEUS_BUDGET):
        k = allocate_k(top_probs, v, budget, k_min=2, k_max=k_max, policy=pol)
        assert int(k.sum().item()) == budget
        assert int(k.min().item()) >= 2 and int(k.max().item()) <= k_max


@pytest.mark.parametrize("wf", [WireFormat.V1_SOA_I32_F16, WireFormat.V2_PACKED_U32])
def test_encoder_chunked_hidden_matches_logits_and_reconciles_residuals(wf: WireFormat) -> None:
    torch.manual_seed(0)
    n, d, v = 45, 32, 300
    h = torch.randn(n, d)
    w = torch.randn(v, d)
    b = torch.randn(v)

    cfg = KilnConfig(
        avg_k=12,
        k_min=2,
        k_max=48,
        teacher_tile_tokens=16,  # force multiple tiles
        wire_format=wf,
        temperature=1.5,
    )
    enc = KilnEncoder(cfg)
    slab_h = enc.encode_from_hidden(h, w, lm_head_bias=b)
    slab_z = enc.encode_from_logits(h @ w.T + b)

    assert torch.equal(slab_h.row_offsets, slab_z.row_offsets)
    assert torch.allclose(slab_h.residual_mass, slab_z.residual_mass, atol=1e-5)

    # Verify sum(quantized_probs) + residual_mass == 1.0 to FP32 precision for every row
    ids, probs = slab_h.decode_v1_views()
    offs = slab_h.row_offsets.tolist()
    for i in range(n):
        row_sum = float(probs[offs[i] : offs[i + 1]].sum().item()) + float(slab_h.residual_mass[i].item())
        assert row_sum == pytest.approx(1.0, abs=1e-5)
        assert slab_h.residual_mass[i].item() >= 0.0
        assert ids[offs[i] : offs[i + 1]].unique().numel() == (offs[i + 1] - offs[i])
