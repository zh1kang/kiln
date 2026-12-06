"""Mathematical correctness & gradcheck tests for kiln's chunked sparse distillation losses."""

from __future__ import annotations

import pytest
import torch

from kiln.config import KilnConfig
from kiln.encoder import KilnEncoder
from kiln.loss import kiln_sparse_kl_loss, sparse_kl_reference
from kiln.types import Backend, Divergence, WireFormat
from tests.conftest import make_heterogeneous_logits


@pytest.mark.parametrize("divergence", [Divergence.FORWARD_KL, Divergence.REVERSE_KL, Divergence.JSD])
@pytest.mark.parametrize("temperature", [0.7, 1.0, 2.5])
@pytest.mark.parametrize("ce_alpha", [0.0, 0.3])
@pytest.mark.parametrize("wf", [WireFormat.V1_SOA_I32_F16, WireFormat.V2_PACKED_U32])
def test_chunked_loss_matches_fp64_reference_fwd_and_bwd(
    divergence: Divergence,
    temperature: float,
    ce_alpha: float,
    wf: WireFormat,
) -> None:
    torch.manual_seed(123)
    n, d, v = 23, 16, 113  # non-power-of-two shapes
    teacher_logits = make_heterogeneous_logits(n, v, seed=123)
    cfg = KilnConfig(avg_k=10, k_min=1, k_max=32, temperature=temperature, wire_format=wf)
    slab = KilnEncoder(cfg).encode_from_logits(teacher_logits)

    h_ref = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
    w_ref = torch.randn(v, d, dtype=torch.float64, requires_grad=True)
    b_ref = torch.randn(v, dtype=torch.float64, requires_grad=True)
    labels = torch.randint(0, v, (n,), dtype=torch.long)
    labels[3] = -100  # test ignore_index

    h_fast = h_ref.detach().clone().requires_grad_(True)
    w_fast = w_ref.detach().clone().requires_grad_(True)
    b_fast = b_ref.detach().clone().requires_grad_(True)

    loss_ref = sparse_kl_reference(
        h_ref,
        w_ref,
        slab,
        bias=b_ref,
        divergence=divergence,
        temperature=temperature,
        ce_alpha=ce_alpha,
        labels=labels,
        compute_dtype=torch.float64,
    )
    loss_fast = kiln_sparse_kl_loss(
        h_fast,
        w_fast,
        slab,
        lm_head_bias=b_fast,
        divergence=divergence,
        temperature=temperature,
        ce_alpha=ce_alpha,
        labels=labels,
        chunk_tokens=7,  # force 4 chunks
        backend=Backend.PYTORCH,
    )

    assert torch.allclose(loss_fast, loss_ref, rtol=1e-6, atol=1e-7)

    # Test non-unit upstream grad_output (gradient accumulation / GradScaler path)
    (loss_ref * 0.25).backward()
    (loss_fast * 0.25).backward()

    assert torch.allclose(h_fast.grad, h_ref.grad, rtol=1e-5, atol=1e-6)
    assert torch.allclose(w_fast.grad, w_ref.grad, rtol=1e-5, atol=1e-6)
    assert torch.allclose(b_fast.grad, b_ref.grad, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("divergence", [Divergence.FORWARD_KL, Divergence.REVERSE_KL, Divergence.JSD])
def test_torch_autograd_gradcheck_fp64(divergence: Divergence) -> None:
    torch.manual_seed(99)
    n, d, v = 5, 4, 19
    teacher_logits = make_heterogeneous_logits(n, v, seed=99)
    cfg = KilnConfig(avg_k=5, k_min=1, k_max=10, temperature=1.5)
    slab = KilnEncoder(cfg).encode_from_logits(teacher_logits)

    h = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
    w = torch.randn(v, d, dtype=torch.float64, requires_grad=True)
    b = torch.randn(v, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([2, -100, 5, 11, 0], dtype=torch.long)

    def _fn(h_in, w_in, b_in):
        return kiln_sparse_kl_loss(
            h_in,
            w_in,
            slab,
            lm_head_bias=b_in,
            divergence=divergence,
            temperature=1.5,
            ce_alpha=0.2,
            labels=labels,
            chunk_tokens=2,
            backend=Backend.PYTORCH,
        )

    assert torch.autograd.gradcheck(_fn, (h, w, b), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_extreme_cancellation_and_zero_residual_stability() -> None:
    """Stress test q_res ~ 1e-12 (student overconfident on S_i) and r_i == 0 (deterministic teacher)."""
    n, d, v = 8, 16, 128
    torch.manual_seed(5)
    # Row 0..3: teacher near-deterministic (r_i == 0); Row 4..7: teacher has nonzero r_i
    teacher_logits = torch.full((n, v), -50.0)
    teacher_logits[:4, 0] = 50.0  # r_i == 0.0 exactly
    teacher_logits[4:, :16] = 0.0  # high entropy -> r_i > 0

    cfg = KilnConfig(avg_k=4, k_min=1, k_max=4, temperature=1.0)
    slab = KilnEncoder(cfg).encode_from_logits(teacher_logits)

    # Make student put 99.9999999% mass on token 0 -> q_res ~ 1e-12!
    h = torch.zeros(n, d, dtype=torch.float32, requires_grad=True)
    w = torch.zeros(v, d, dtype=torch.float32, requires_grad=True)
    b = torch.full((v,), -25.0, dtype=torch.float32)
    b[0] = 5.0
    b = b.requires_grad_(True)

    for div in (Divergence.FORWARD_KL, Divergence.REVERSE_KL, Divergence.JSD):
        h.grad = w.grad = b.grad = None
        loss = kiln_sparse_kl_loss(h, w, slab, lm_head_bias=b, divergence=div, backend=Backend.PYTORCH)
        assert torch.isfinite(loss), f"Non-finite loss for {div}: {loss}"
        loss.backward()
        assert torch.isfinite(h.grad).all(), f"Non-finite dH for {div}"
        assert torch.isfinite(w.grad).all(), f"Non-finite dW for {div}"
        assert torch.isfinite(b.grad).all(), f"Non-finite dB for {div}"
