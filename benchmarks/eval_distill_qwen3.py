"""Tier 5 Evaluation: End-to-end Qwen3-1.7B -> Qwen3-0.6B distillation benchmark.

Compares matched byte-budget `fixed_topk` vs `kiln` adaptive `kl_greedy` (V1 & V2)
with identical optimizer hyperparameters, reporting:
    - Tokenizer & weight-tying compatibility verification
    - Supervised tokens/sec, peak GPU VRAM, bytes transferred per batch
    - Validation full-vocab KL(teacher || student) and perplexity before & after distillation
"""

from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F

from kiln.config import KilnConfig
from kiln.trainer import (
    KilnDistillationEngine,
    verify_model_pair_compatibility,
    verify_tokenizer_compatibility,
)
from kiln.types import AllocatorPolicy, Divergence, WireFormat


@torch.inference_mode()
def evaluate_full_vocab_kl(
    student,
    teacher,
    val_batches: list[dict[str, torch.Tensor]],
    student_dev: torch.device,
    teacher_dev: torch.device,
) -> dict[str, float]:
    student.eval()
    total_kl = 0.0
    total_ce = 0.0
    total_toks = 0
    for b in val_batches:
        inp_s = b["input_ids"].to(student_dev)
        lbl_s = b["labels"].to(student_dev)
        inp_t = b["input_ids"].to(teacher_dev)

        s_logits = student(input_ids=inp_s).logits[:, :-1, :].float()
        t_logits = teacher(input_ids=inp_t).logits[:, :-1, :].float().to(student_dev)
        shift_lbl = lbl_s[:, 1:]
        mask = shift_lbl != -100
        if not mask.any():
            continue

        s_sup = s_logits[mask]
        t_sup = t_logits[mask]
        y_sup = shift_lbl[mask]

        log_q = F.log_softmax(s_sup, dim=-1)
        log_p = F.log_softmax(t_sup, dim=-1)
        p = torch.exp(log_p)
        kl = (p * (log_p - log_q)).sum(dim=-1).sum().item()
        ce = F.cross_entropy(s_sup, y_sup, reduction="sum").item()
        total_kl += kl
        total_ce += ce
        total_toks += int(mask.sum().item())

    student.train()
    mean_kl = total_kl / max(1, total_toks)
    mean_ce = total_ce / max(1, total_toks)
    return {"val_full_kl": mean_kl, "val_ce": mean_ce, "val_ppl": float(torch.exp(torch.tensor(mean_ce)).item())}


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--student", type=str, default="Qwen/Qwen3-0.6B")
    ap.add_argument("--teacher", type=str, default="Qwen/Qwen3-1.7B")
    ap.add_argument("--allocator", type=str, default="kl_greedy", choices=["kl_greedy", "fixed_topk", "mass_threshold", "nucleus_budget"])
    ap.add_argument("--wire-format", type=str, default="soa_i32_f16", choices=["soa_i32_f16", "packed_u32"])
    ap.add_argument("--avg-k", type=int, default=32)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    s_tok = AutoTokenizer.from_pretrained(args.student)
    t_tok = AutoTokenizer.from_pretrained(args.teacher)
    tok_rep = verify_tokenizer_compatibility(s_tok, t_tok, strict=True)
    print(f"Tokenizer check PASSED: vocab={tok_rep.student_vocab_size}, hash_match={tok_rep.vocab_hash_match}")

    s_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t_dev = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else s_dev)
    dtype = torch.bfloat16 if s_dev.type == "cuda" else torch.float32

    student = AutoModelForCausalLM.from_pretrained(args.student, torch_dtype=dtype).to(s_dev)
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, torch_dtype=dtype).to(t_dev)
    m_rep = verify_model_pair_compatibility(student, teacher, strict=True)
    print(f"Model check PASSED: student_tied={m_rep.student_tied_embeddings}, teacher_tied={m_rep.teacher_tied_embeddings}")

    # Build deterministic token batches (replace with HF datasets for full downstream runs)
    torch.manual_seed(42)
    sample_texts = [
        "Explain the mathematics of adaptive top-k knowledge distillation with a residual probability bucket. " * 25,
        "Solve for x: 3x + 17 = 56. First subtract 17 from both sides to get 3x = 39, then divide by 3 to get x = 13. " * 20,
        "In Triton GPU programming, coalesced memory loads across contiguous vocabulary blocks maximize HBM bandwidth utilization. " * 20,
    ]
    encoded = [s_tok(t, truncation=True, max_length=args.seq_len, padding="max_length", return_tensors="pt") for t in sample_texts]
    batches = []
    for i in range(args.steps + 4):
        items = [encoded[(i + j) % len(encoded)] for j in range(args.batch_size)]
        inp = torch.cat([x["input_ids"] for x in items], dim=0)
        attn = torch.cat([x["attention_mask"] for x in items], dim=0)
        lbl = inp.clone()
        lbl[attn == 0] = -100
        batches.append({"input_ids": inp, "attention_mask": attn, "labels": lbl})

    train_batches, val_batches = batches[: args.steps], batches[args.steps :]

    cfg = KilnConfig(
        avg_k=args.avg_k,
        k_min=args.avg_k if args.allocator == "fixed_topk" else 4,
        k_max=args.avg_k if args.allocator == "fixed_topk" else 256,
        allocator=AllocatorPolicy(args.allocator),
        wire_format=args.wire_format,
        divergence=Divergence.FORWARD_KL,
        temperature=1.0,
        queue_depth=4,
    )
    engine = KilnDistillationEngine(student, teacher, cfg, student_device=s_dev, teacher_device=t_dev)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr)

    pre_eval = evaluate_full_vocab_kl(student, teacher, val_batches, s_dev, t_dev)
    if s_dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(s_dev)

    t0 = time.perf_counter()
    total_sup_toks = 0
    total_wire_bytes = 0
    step_losses = []

    student.train()
    for batch, slab in engine.iter_async_prefetched(iter(train_batches), max_tokens_per_batch=args.batch_size * args.seq_len):
        opt.zero_grad(set_to_none=True)
        loss = engine.compute_distillation_loss(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            sparse_batch=slab,
        )
        loss.backward()
        opt.step()
        total_sup_toks += slab.num_tokens
        total_wire_bytes += slab.valid_bytes
        step_losses.append(float(loss.item()))

    if s_dev.type == "cuda":
        torch.cuda.synchronize(s_dev)
    wall_s = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(s_dev) / (1024 * 1024) if s_dev.type == "cuda" else 0.0
    post_eval = evaluate_full_vocab_kl(student, teacher, val_batches, s_dev, t_dev)

    report = {
        "student": args.student,
        "teacher": args.teacher,
        "allocator": args.allocator,
        "wire_format": args.wire_format,
        "avg_k": args.avg_k,
        "steps": args.steps,
        "sup_tok_per_s": round(total_sup_toks / wall_s, 1),
        "avg_bytes_per_batch": round(total_wire_bytes / max(1, len(step_losses)), 1),
        "peak_student_vram_mb": round(peak_mb, 1),
        "train_loss_start": round(step_losses[0], 5),
        "train_loss_end": round(step_losses[-1], 5),
        "pre_eval": pre_eval,
        "post_eval": post_eval,
    }
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
