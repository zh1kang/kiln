"""Tier 4 Benchmark: Async transport overlap, effective bandwidth, and stall telemetry."""

from __future__ import annotations

import argparse
import json
import threading
import time

import torch

from kiln.config import KilnConfig, compute_slab_bytes
from kiln.encoder import KilnEncoder
from kiln.transport import CudaP2PRingBufferTransport, PinnedRingBufferTransport
from kiln.types import WireFormat


def run_transport_bench(
    n_tokens: int = 8192,
    avg_k: int = 32,
    num_batches: int = 40,
    queue_depths: list[int] = [1, 2, 4, 8],
    simulated_student_ms: float = 15.0,
    simulated_teacher_ms: float = 10.0,
    wire_format: WireFormat = WireFormat.V1_SOA_I32_F16,
) -> list[dict]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    consumer_dev = "cuda:1" if torch.cuda.device_count() >= 2 else device

    cfg = KilnConfig(avg_k=avg_k, k_min=4, k_max=256, wire_format=wire_format)
    max_entries = cfg.entry_budget_for_tokens(n_tokens)
    max_bytes = compute_slab_bytes(n_tokens, max_entries, wire_format)

    # Pre-build a realistic slab on producer device
    top_ids = torch.randint(0, 151936, (n_tokens, 256), device=device, dtype=torch.int32)
    top_probs = torch.softmax(torch.randn(n_tokens, 256, device=device), dim=-1).sort(dim=-1, descending=True).values
    sample_slab = KilnEncoder(cfg).encode_from_topk(top_ids, top_probs, vocab_size=151936)

    rows = []
    for qd in queue_depths:
        for mode in (["pinned", "p2p"] if (torch.cuda.is_available() and CudaP2PRingBufferTransport.supports_p2p(device, consumer_dev)) else ["pinned"]):
            if mode == "p2p":
                chan = CudaP2PRingBufferTransport(max_bytes, device, consumer_dev, queue_depth=qd)
            else:
                chan = PinnedRingBufferTransport(max_bytes, queue_depth=qd, consumer_device=consumer_dev, producer_device=device)

            def _prod():
                for _ in range(num_batches):
                    if simulated_teacher_ms > 0:
                        time.sleep(simulated_teacher_ms / 1e3)
                    chan.put(sample_slab)
                chan.close()

            t0 = time.perf_counter()
            th = threading.Thread(target=_prod)
            th.start()
            got = 0
            while True:
                item = chan.get()
                if item is None:
                    break
                got += 1
                if simulated_student_ms > 0:
                    time.sleep(simulated_student_ms / 1e3)
            th.join()
            wall_s = time.perf_counter() - t0
            summary = chan.telemetry.summary()
            rows.append({
                "mode": mode,
                "queue_depth": qd,
                "batches": got,
                "slab_mb": round(sample_slab.valid_bytes / 1e6, 3),
                "wall_s": round(wall_s, 3),
                "sup_tok_per_s": round((got * n_tokens) / wall_s, 1),
                "consumer_wait_ms": round(float(summary["mean_consumer_wait_ms"]), 3),
                "producer_wait_ms": round(float(summary["mean_producer_wait_ms"]), 3),
                "transfer_ms": round(float(summary["mean_transfer_ms"]), 3),
                "effective_gbps": round(float(summary["effective_gbps"]), 2),
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tokens", type=int, default=8192)
    ap.add_argument("--avg-k", type=int, default=32)
    ap.add_argument("--num-batches", type=int, default=30)
    ap.add_argument("--student-ms", type=float, default=12.0)
    ap.add_argument("--teacher-ms", type=float, default=8.0)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    rows = run_transport_bench(
        n_tokens=args.n_tokens,
        avg_k=args.avg_k,
        num_batches=args.num_batches,
        simulated_student_ms=args.student_ms,
        simulated_teacher_ms=args.teacher_ms,
    )
    print(f"{'Mode':<8} {'Q':>3} {'Slab MB':>8} {'tok/s':>10} {'ConsWait ms':>12} {'ProdWait ms':>12} {'Xfer ms':>9} {'Eff GB/s':>9}")
    print("-" * 78)
    for r in rows:
        print(
            f"{r['mode']:<8} {r['queue_depth']:>3} {r['slab_mb']:>8.3f} {r['sup_tok_per_s']:>10.1f} "
            f"{r['consumer_wait_ms']:>12.3f} {r['producer_wait_ms']:>12.3f} {r['transfer_ms']:>9.3f} {r['effective_gbps']:>9.2f}"
        )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
