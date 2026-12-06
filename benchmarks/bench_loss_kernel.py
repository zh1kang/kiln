"""Tier 2 Benchmark: Loss kernel latency, throughput, peak VRAM, and CSR overhead.

Compares:
    B0: Dense BF16 PyTorch KD (materializes [N, V] logits + F.kl_div)
    B2: Fixed Top-K Padded PyTorch (gather/scatter with residual bucket)
    B3: Fixed Top-K + kiln Fused Triton Kernel (isolates kernel speed from adaptive allocation)
    K1: kiln Adaptive kl_greedy (V1_SOA_I32_F16, 6 B/entry) + Triton Kernel
    K2: kiln Adaptive kl_greedy (V2_PACKED_U32, 4 B/entry) + Triton Kernel
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

import torch
import torch.nn.functional as F

from kiln.config import KilnConfig
from kiln.encoder import KilnEncoder
from kiln.loss import HAS_TRITON, kiln_sparse_kl_loss
from kiln.types import AllocatorPolicy, Backend, Divergence, WireFormat


def _bench_fn(fn, warmup: int = 3, iters: int = 10, device: str = "cuda") -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / iters
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        return ms, peak_mb
    import time
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1e3 / iters, 0.0


def run_benchmark(
    n_list: list[int],
    vocab_size: int = 151936,
    hidden_dim: int = 1024,
    avg_k: int = 32,
    k_max: int = 256,
    warmup: int = 3,
    iters: int = 10,
) -> list[dict[str, Any]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    backend = Backend.TRITON if (device == "cuda" and HAS_TRITON) else Backend.PYTORCH

    w = torch.randn(vocab_size, hidden_dim, device=device, dtype=dtype, requires_grad=True)
    results: list[dict[str, Any]] = []

    for n in n_list:
        h = torch.randn(n, hidden_dim, device=device, dtype=dtype, requires_grad=True)
        t_h = torch.randn(n, hidden_dim, device=device, dtype=dtype)
        t_w = torch.randn(vocab_size, hidden_dim, device=device, dtype=dtype)

        # Build teacher sparse targets once (using chunked encoder so we don't OOM!)
        cfg_fixed = KilnConfig(avg_k=avg_k, k_min=avg_k, k_max=avg_k, allocator=AllocatorPolicy.FIXED_TOPK, wire_format=WireFormat.V1_SOA_I32_F16, backend=backend)
        cfg_k1 = KilnConfig(avg_k=avg_k, k_min=4, k_max=k_max, allocator=AllocatorPolicy.KL_GREEDY, wire_format=WireFormat.V1_SOA_I32_F16, backend=backend)
        cfg_k2 = KilnConfig(avg_k=avg_k, k_min=4, k_max=k_max, allocator=AllocatorPolicy.KL_GREEDY, wire_format=WireFormat.V2_PACKED_U32, backend=backend)

        top_ids, top_probs = KilnEncoder(cfg_k1).extract_topk_from_hidden(t_h, t_w)
        slab_fixed = KilnEncoder(cfg_fixed).encode_from_topk(top_ids[:, :avg_k], top_probs[:, :avg_k], vocab_size)
        slab_k1 = KilnEncoder(cfg_k1).encode_from_topk(top_ids, top_probs, vocab_size)
        slab_k2 = KilnEncoder(cfg_k2).encode_from_topk(top_ids, top_probs, vocab_size)

        # Also prepare padded [N, avg_k] tensors for B2 baseline
        b2_ids = top_ids[:, :avg_k].long().clone()
        b2_probs = top_probs[:, :avg_k].to(torch.float32).clone()
        b2_res = (1.0 - b2_probs.sum(dim=-1)).clamp(min=0.0).clone()

        def _zero():
            h.grad = None
            w.grad = None

        # B0: Dense BF16 PyTorch KD
        b0_entry: dict[str, Any] = {"name": "B0_dense_pytorch", "N": n, "V": vocab_size, "avg_k": avg_k}
        t_dense_probs = None
        try:
            with torch.no_grad():
                t_dense_probs = torch.softmax((t_h @ t_w.T).float(), dim=-1).to(dtype)

            def _run_b0():
                _zero()
                z = h @ w.T
                log_q = F.log_softmax(z.float(), dim=-1)
                loss = F.kl_div(log_q, t_dense_probs.float(), reduction="batchmean")
                loss.backward()

            ms, peak = _bench_fn(_run_b0, warmup=warmup, iters=iters, device=device)
            b0_entry.update(ms=round(ms, 3), tok_per_s=round(n / (ms / 1e3), 1), peak_mb=round(peak, 1), payload_mb=round(n * vocab_size * 2 / 1e6, 2))
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                b0_entry.update(ms=math.nan, tok_per_s=0.0, peak_mb=math.nan, oom=True, payload_mb=round(n * vocab_size * 2 / 1e6, 2))
            else:
                raise
        finally:
            del t_dense_probs
            if device == "cuda":
                torch.cuda.empty_cache()
        results.append(b0_entry)

        # B2: Fixed Top-K Padded PyTorch (materializes [N, V] student logits, no fusion)
        b2_entry: dict[str, Any] = {"name": "B2_fixed_topk_pytorch", "N": n, "V": vocab_size, "avg_k": avg_k}
        try:
            def _run_b2():
                _zero()
                z = (h @ w.T).float()
                l_full = torch.logsumexp(z, dim=-1)
                z_s = torch.gather(z, 1, b2_ids)
                log_q_s = z_s - l_full.unsqueeze(-1)
                q_s_sum = torch.exp(log_q_s).sum(dim=-1).clamp(max=1.0 - 1e-7)
                log_q_res = torch.log1p(-q_s_sum)
                loss = -(b2_probs * log_q_s).sum(dim=-1) - b2_res * log_q_res
                loss.mean().backward()

            ms, peak = _bench_fn(_run_b2, warmup=warmup, iters=iters, device=device)
            b2_entry.update(ms=round(ms, 3), tok_per_s=round(n / (ms / 1e3), 1), peak_mb=round(peak, 1), payload_mb=round(slab_fixed.valid_bytes / 1e6, 3))
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                b2_entry.update(ms=math.nan, tok_per_s=0.0, peak_mb=math.nan, oom=True, payload_mb=round(slab_fixed.valid_bytes / 1e6, 3))
                torch.cuda.empty_cache()
            else:
                raise
        results.append(b2_entry)

        # B3, K1, K2: kiln chunked fused Triton kernel
        for label, cfg, slab in [
            ("B3_fixed_topk_kiln_triton", cfg_fixed, slab_fixed),
            ("K1_adaptive_v1_triton", cfg_k1, slab_k1),
            ("K2_adaptive_v2_u32_triton", cfg_k2, slab_k2),
        ]:
            def _run_kiln(s=slab, c=cfg):
                _zero()
                loss = kiln_sparse_kl_loss(h, w, s, config=c, divergence=Divergence.FORWARD_KL)
                loss.backward()

            ms, peak = _bench_fn(_run_kiln, warmup=warmup, iters=iters, device=device)
            results.append({
                "name": label,
                "N": n,
                "V": vocab_size,
                "avg_k": avg_k,
                "ms": round(ms, 3),
                "tok_per_s": round(n / (ms / 1e3), 1),
                "peak_mb": round(peak, 1),
                "payload_mb": round(slab.valid_bytes / 1e6, 3),
            })

        del h, t_h, t_w, top_ids, top_probs, slab_fixed, slab_k1, slab_k2
        if device == "cuda":
            torch.cuda.empty_cache()

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-list", type=int, nargs="+", default=[1024, 4096, 8192, 16384, 29696])
    ap.add_argument("--vocab-size", type=int, default=151936)
    ap.add_argument("--hidden-dim", type=int, default=1024)
    ap.add_argument("--avg-k", type=int, default=32)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    rows = run_benchmark(args.n_list, args.vocab_size, args.hidden_dim, args.avg_k)
    print(f"{'Method':<28} {'N':>6} {'ms':>9} {'tok/s':>11} {'Peak MB':>10} {'Payload MB':>11}")
    print("-" * 80)
    for r in rows:
        ms_s = "OOM" if r.get("oom") else f"{r['ms']:.2f}"
        pk_s = "OOM" if r.get("oom") else f"{r['peak_mb']:.1f}"
        print(f"{r['name']:<28} {r['N']:>6} {ms_s:>9} {r['tok_per_s']:>11.1f} {pk_s:>10} {r['payload_mb']:>11.3f}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
