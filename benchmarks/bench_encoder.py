"""Teacher encoder latency & peak VRAM breakdown (chunked top-K_max + allocator + sync-free pack)."""

from __future__ import annotations

import argparse
import json
import time

import torch

from kiln.config import KilnConfig
from kiln.encoder import KilnEncoder, allocate_k, pack_topk_to_slab
from kiln.types import AllocatorPolicy, Backend, WireFormat


def _time_ms(fn, warmup: int = 3, iters: int = 10) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters, torch.cuda.max_memory_allocated() / (1024 * 1024)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1e3 / iters, 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tokens", type=int, default=8192)
    ap.add_argument("--vocab-size", type=int, default=151936)
    ap.add_argument("--hidden-dim", type=int, default=2048)  # Qwen3-1.7B
    ap.add_argument("--avg-k", type=int, default=32)
    ap.add_argument("--k-max", type=int, default=256)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    h = torch.randn(args.n_tokens, args.hidden_dim, device=device, dtype=dtype)
    w = torch.randn(args.vocab_size, args.hidden_dim, device=device, dtype=dtype)

    results = []
    for policy in [AllocatorPolicy.KL_GREEDY, AllocatorPolicy.MASS_THRESHOLD, AllocatorPolicy.NUCLEUS_BUDGET, AllocatorPolicy.FIXED_TOPK]:
        for wf in [WireFormat.V1_SOA_I32_F16, WireFormat.V2_PACKED_U32]:
            cfg = KilnConfig(avg_k=args.avg_k, k_min=4, k_max=args.k_max, allocator=policy, wire_format=wf, backend=Backend.AUTO)
            enc = KilnEncoder(cfg)

            top_ids, top_probs = enc.extract_topk_from_hidden(h, w)
            entry_budget = cfg.entry_budget_for_tokens(args.n_tokens)
            k_row = allocate_k(top_probs, args.vocab_size, entry_budget, cfg.k_min, cfg.k_max, policy)
            slab0 = pack_topk_to_slab(top_ids, top_probs, k_row, entry_budget, args.vocab_size, wf)
            prealloc = torch.empty(slab0.valid_bytes, dtype=torch.uint8, device=device)

            t_topk, pk_topk = _time_ms(lambda: enc.extract_topk_from_hidden(h, w))
            t_alloc, _ = _time_ms(lambda: allocate_k(top_probs, args.vocab_size, entry_budget, cfg.k_min, cfg.k_max, policy))
            t_pack, _ = _time_ms(lambda: pack_topk_to_slab(top_ids, top_probs, k_row, entry_budget, args.vocab_size, wf, backing_slab=prealloc))
            t_total, pk_total = _time_ms(lambda: enc.encode_from_hidden(h, w, backing_slab=prealloc))

            dense_mb = args.n_tokens * args.vocab_size * 2 / 1e6
            slab_mb = slab0.valid_bytes / 1e6
            row = {
                "policy": policy.value,
                "wire_format": wf.name,
                "topk_ms": round(t_topk, 3),
                "alloc_ms": round(t_alloc, 3),
                "pack_ms": round(t_pack, 3),
                "total_ms": round(t_total, 3),
                "peak_vram_mb": round(pk_total, 1),
                "slab_mb": round(slab_mb, 3),
                "compression_x": round(dense_mb / slab_mb, 1),
            }
            results.append(row)

    print(f"{'Policy':<16} {'Format':<16} {'TopK ms':>8} {'Alloc ms':>9} {'Pack ms':>8} {'Total ms':>9} {'Peak MB':>9} {'Slab MB':>8} {'Ratio':>8}")
    print("-" * 92)
    for r in results:
        print(
            f"{r['policy']:<16} {r['wire_format']:<16} {r['topk_ms']:>8.2f} {r['alloc_ms']:>9.3f} "
            f"{r['pack_ms']:>8.3f} {r['total_ms']:>9.2f} {r['peak_vram_mb']:>9.1f} {r['slab_mb']:>8.3f} {r['compression_x']:>7.0f}x"
        )

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
