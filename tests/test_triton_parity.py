"""CUDA Triton vs PyTorch parity & zero-sync verification tests (auto-skipped without CUDA)."""

from __future__ import annotations

import pytest
import torch

from kiln.config import KilnConfig
from kiln.encoder import KilnEncoder
from kiln.loss import HAS_TRITON, kiln_sparse_kl_loss
from kiln.types import AllocatorPolicy, Backend, Divergence, WireFormat
from tests.conftest import make_heterogeneous_logits

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="Requires CUDA GPU and Triton",
)


@pytest.mark.parametrize("divergence", [Divergence.FORWARD_KL, Divergence.REVERSE_KL, Divergence.JSD])
@pytest.mark.parametrize("wf", [WireFormat.V1_SOA_I32_F16, WireFormat.V2_PACKED_U32])
@pytest.mark.parametrize("temperature", [1.0, 2.0])
@pytest.mark.parametrize("ce_alpha", [0.0, 0.25])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_loss_matches_pytorch_on_cuda(
    divergence: Divergence,
    wf: WireFormat,
    temperature: float,
    ce_alpha: float,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    n, d, v = 67, 64, 4129  # non-power-of-two vocab & batch

    t_logits = make_heterogeneous_logits(n, v, device=device, dtype=torch.float32, seed=42)
    cfg = KilnConfig(avg_k=24, k_min=2, k_max=128, wire_format=wf, temperature=temperature)
    slab = KilnEncoder(cfg).encode_from_logits(t_logits)

    h_pt = torch.randn(n, d, device=device, dtype=dtype, requires_grad=True)
    w_pt = torch.randn(v, d, device=device, dtype=dtype, requires_grad=True)
    b_pt = torch.randn(v, device=device, dtype=dtype, requires_grad=True)
    labels = torch.randint(0, v, (n,), device=device)
    labels[::7] = -100

    h_tr = h_pt.detach().clone().requires_grad_(True)
    w_tr = w_pt.detach().clone().requires_grad_(True)
    b_tr = b_pt.detach().clone().requires_grad_(True)

    loss_pt = kiln_sparse_kl_loss(
        h_pt, w_pt, slab, lm_head_bias=b_pt,
        divergence=divergence, temperature=temperature, ce_alpha=ce_alpha,
        labels=labels, chunk_tokens=32, backend=Backend.PYTORCH,
    )
    loss_tr = kiln_sparse_kl_loss(
        h_tr, w_tr, slab, lm_head_bias=b_tr,
        divergence=divergence, temperature=temperature, ce_alpha=ce_alpha,
        labels=labels, chunk_tokens=32, backend=Backend.TRITON,
    )

    rtol = 1e-3 if dtype == torch.float32 else 2e-2
    atol = 1e-4 if dtype == torch.float32 else 2e-2
    assert torch.allclose(loss_tr.float(), loss_pt.float(), rtol=rtol, atol=atol)

    loss_pt.backward()
    loss_tr.backward()
    assert torch.allclose(h_tr.grad.float(), h_pt.grad.float(), rtol=rtol, atol=atol)
    assert torch.allclose(w_tr.grad.float(), w_pt.grad.float(), rtol=rtol, atol=atol)
    assert torch.allclose(b_tr.grad.float(), b_pt.grad.float(), rtol=rtol, atol=atol)


@pytest.mark.parametrize("wf", [WireFormat.V1_SOA_I32_F16, WireFormat.V2_PACKED_U32])
def test_triton_encoder_pack_matches_pytorch_and_is_sync_free(wf: WireFormat) -> None:
    device = torch.device("cuda")
    n, d, v = 256, 64, 4096
    h = torch.randn(n, d, device=device, dtype=torch.bfloat16)
    w = torch.randn(v, d, device=device, dtype=torch.bfloat16)

    cfg_tr = KilnConfig(avg_k=32, k_min=4, k_max=128, wire_format=wf, allocator=AllocatorPolicy.KL_GREEDY, backend=Backend.TRITON)
    cfg_pt = KilnConfig(avg_k=32, k_min=4, k_max=128, wire_format=wf, allocator=AllocatorPolicy.KL_GREEDY, backend=Backend.PYTORCH)

    # Warm up Triton compilation before sync check
    slab_tr = KilnEncoder(cfg_tr).encode_from_hidden(h, w)
    slab_pt = KilnEncoder(cfg_pt).encode_from_hidden(h, w)

    assert torch.equal(slab_tr.row_offsets, slab_pt.row_offsets)
    assert torch.allclose(slab_tr.residual_mass, slab_pt.residual_mass, atol=1e-4)

    # Verify ZERO CPU-GPU syncs during steady-state encode_from_hidden on CUDA!
    prealloc = torch.empty(slab_tr.valid_bytes, dtype=torch.uint8, device=device)
    enc = KilnEncoder(cfg_tr)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _ = enc.encode_from_hidden(h, w, backing_slab=prealloc)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_triton_radix_kth_matches_torch_kthvalue_exactly() -> None:
    from kiln.encoder.triton_encoder import triton_radix_kth_largest_nonneg_fp32

    device = torch.device("cuda")
    torch.manual_seed(7)
    x = torch.cat([
        torch.rand(100_000, device=device, dtype=torch.float32),
        torch.zeros(5_000, device=device, dtype=torch.float32),
        torch.full((2_000,), -0.0, device=device, dtype=torch.float32),
        torch.full((3_000,), 0.125, device=device, dtype=torch.float32),
    ])
    m = x.numel()
    for k_largest in [1, 17, 3_500, 50_000, m - 10, m]:
        got = triton_radix_kth_largest_nonneg_fp32(x, k_largest)
        ref = torch.kthvalue(x, m - k_largest + 1).values
        assert got.item() == ref.item(), f"k={k_largest}: got {got.item()} != ref {ref.item()}"
