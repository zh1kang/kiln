"""Tier 3 Benchmark: Exact KL distortion & retained mass vs byte budget (Pareto curves).

Runs on frozen Qwen/Qwen3-1.7B teacher logits when available, or realistic heterogeneous
synthetic Zipf/LLM distributions otherwise. Compares fixed_topk vs kl_greedy vs
mass_threshold vs nucleus_budget across identical byte budgets (V1 6 B/entry & V2 4 B/entry).
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import torch

from kiln.config import KilnConfig
from kiln.encoder import allocate_k
from kiln.types import AllocatorPolicy, WireFormat


def exact_full_vocab_kl_distortion(
    probs_full: torch.Tensor,  # [N, V] float32
    top_ids: torch.Tensor,     # [N, K_max]
    top_probs: torch.Tensor,   # [N, K_max]
    k_per_row: torch.Tensor,   # [N]
) -> tuple[float, float, float]:
    """Compute mean D_KL(p || p_tilde^(k)), mean omitted mass, and p95 omitted mass."""
    n, v = probs_full.shape
    # Full distribution entropy H(p) = -sum p log p
    pos = probs_full > 1e-12
    neg_h = torch.where(pos, probs_full * torch.log(probs_full.clamp(min=1e-12)), torch.zeros_like(probs_full)).sum(dim=-1)

    col_idx = torch.arange(top_probs.shape[1], device=top_probs.device).unsqueeze(0)
    mask = col_idx < k_per_row.unsqueeze(1)
    kept_p = torch.where(mask, top_probs, torch.zeros_like(top_probs))
    kept_pos = kept_p > 1e-12
    kept_plogp = torch.where(kept_pos, kept_p * torch.log(kept_p.clamp(min=1e-12)), torch.zeros_like(kept_p)).sum(dim=-1)

    r = (1.0 - kept_p.sum(dim=-1)).clamp(min=0.0)
    tail_v = (v - k_per_row.float()).clamp(min=1.0)
    tail_cross = torch.where(
        r > 1e-12,
        r * torch.log((r / tail_v).clamp(min=1e-30)),
        torch.zeros_like(r),
    )
    # D_KL(p || p_tilde) = sum_{j>k} p_j log p_j - r log(r / (V-k))
    #                    = (neg_h - kept_plogp) - tail_cross
    kl_per_row = (neg_h - kept_plogp - tail_cross).clamp(min=0.0)
    return (
        float(kl_per_row.mean().item()),
        float(r.mean().item()),
        float(torch.quantile(r, 0.95).item()),
    )


def collect_teacher_probs_qwen(
    model_name: str,
    n_tokens: int,
    temperature: float,
    device: str,
) -> torch.Tensor:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = [
        "Solve step by step: A bakery sells 37 loaves of bread on Monday and twice as many on Tuesday. How many loaves in total? Answer:",
        "Write a clean Python function to compute the longest increasing subsequence in O(n log n) time:\n```python\n",
        "Explain how CUDA warp divergence and shared memory bank conflicts affect Triton kernel throughput on H100 GPUs:",
        "In probability theory, Jensen's inequality states that for a convex function f and random variable X,",
        "Translate the following technical abstract about knowledge distillation and sparse KL divergence into clear bullet points:",
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n",
    ]
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device)
    model.eval()

    all_probs = []
    collected = 0
    with torch.inference_mode():
        # Generate continuations so we evaluate realistic on-policy + off-policy token positions!
        for p in prompts:
            if collected >= n_tokens:
                break
            enc = tok(p, return_tensors="pt").to(device)
            gen = model.generate(
                **enc, max_new_tokens=256, do_sample=True, temperature=0.8, pad_token_id=tok.eos_token_id
            )
            out = model(gen)
            logits = out.logits[0, :-1].float() / temperature
            probs = torch.softmax(logits, dim=-1)
            take = min(probs.shape[0], n_tokens - collected)
            all_probs.append(probs[:take])
            collected += take
    return torch.cat(all_probs, dim=0)


def collect_synthetic_llm_probs(n_tokens: int, vocab_size: int, device: str) -> torch.Tensor:
    """Power-law + heterogeneous entropy mixture mimicking real LLM next-token distributions."""
    torch.manual_seed(0)
    # Draw per-token inverse temperatures spanning confident (syntax/answers) to uncertain (open phrasing)
    ranks = torch.arange(1, vocab_size + 1, device=device, dtype=torch.float32)
    log_ranks = torch.log(ranks)
    alphas = torch.cat([
        torch.empty(n_tokens // 2, device=device).uniform_(2.2, 4.0),   # peaked positions
        torch.empty(n_tokens // 4, device=device).uniform_(1.3, 2.0),   # moderate entropy
        torch.empty(n_tokens - 3 * (n_tokens // 4), device=device).uniform_(0.95, 1.3),  # high entropy
    ])
    logits = -alphas[:, None] * log_ranks[None, :]
    return torch.softmax(logits, dim=-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="", help="HF teacher checkpoint (e.g. Qwen/Qwen3-1.7B); empty uses synthetic LLM mixture")
    ap.add_argument("--n-tokens", type=int, default=1024)
    ap.add_argument("--vocab-size", type=int, default=151936)
    ap.add_argument("--k-max", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--budgets", type=float, nargs="+", default=[64.0, 128.0, 200.0, 384.0, 768.0])
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.model:
        probs_full = collect_teacher_probs_qwen(args.model, args.n_tokens, args.temperature, device)
    else:
        probs_full = collect_synthetic_llm_probs(args.n_tokens, args.vocab_size, device)

    n, v = probs_full.shape
    top_probs, top_ids = torch.topk(probs_full, k=args.k_max, dim=-1, sorted=True)

    rows: list[dict[str, Any]] = []
    configs = [
        (AllocatorPolicy.FIXED_TOPK, WireFormat.V1_SOA_I32_F16, "fixed_topk_v1"),
        (AllocatorPolicy.MASS_THRESHOLD, WireFormat.V1_SOA_I32_F16, "mass_thresh_v1"),
        (AllocatorPolicy.NUCLEUS_BUDGET, WireFormat.V1_SOA_I32_F16, "nucleus_v1"),
        (AllocatorPolicy.KL_GREEDY, WireFormat.V1_SOA_I32_F16, "kl_greedy_v1"),
        (AllocatorPolicy.KL_GREEDY, WireFormat.V2_PACKED_U32, "kl_greedy_v2_u32"),
    ]

    for bpt in args.budgets:
        for pol, wf, label in configs:
            cfg = KilnConfig(byte_budget_per_token=bpt, k_min=2, k_max=args.k_max, allocator=pol, wire_format=wf)
            budget = cfg.entry_budget_for_tokens(n)
            k_row = allocate_k(top_probs, v, budget, cfg.k_min, cfg.k_max, pol)
            mean_kl, mean_r, p95_r = exact_full_vocab_kl_distortion(probs_full, top_ids, top_probs, k_row)
            rows.append({
                "bytes_per_tok": bpt,
                "method": label,
                "avg_k": round(float(k_row.float().mean().item()), 2),
                "mean_kl_distortion": round(mean_kl, 6),
                "mean_residual_mass": round(mean_r, 6),
                "p95_residual_mass": round(p95_r, 6),
            })

    print(f"{'B/tok':>6} {'Method':<18} {'avg_k':>6} {'Mean KL Dist':>14} {'Mean Tail Mass':>15} {'P95 Tail Mass':>14}")
    print("-" * 78)
    for r in rows:
        print(
            f"{r['bytes_per_tok']:>6.0f} {r['method']:<18} {r['avg_k']:>6.1f} "
            f"{r['mean_kl_distortion']:>14.6f} {r['mean_residual_mass']:>15.6f} {r['p95_residual_mass']:>14.6f}"
        )

    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
