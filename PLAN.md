# `kiln` — Architecture & Hyperoptimized Implementation Plan

> **A bandwidth-efficient, byte-budgeted adaptive distillation engine** for transferring knowledge from larger teacher LLMs into smaller student LLMs without materializing, transferring, or storing dense `[N, V]` probability tensors.

---

## 1. Executive Summary & Core Engineering Thesis

Standard knowledge distillation materializes dense `[N, V]` logits on both teacher and student GPUs. For Qwen3 (`V = 151,936`) at `N = 29,696` supervised token positions in BF16, dense logits alone consume **9.02 GB** per pass (and **~18 GB** with autograd saved activations). Existing frameworks (TRL, verl, Liger Kernel) address pieces of this problem via fixed top-$k$ compression, async teacher scoring, or chunked dense KL kernels.

**`kiln`'s specific contribution** is an **adaptive, globally byte-budgeted distillation pipeline** that allocates variable probability support $k_i \in [k_{\min}, K_{\max}]$ across token positions $i \in \{1, \dots, N\}$ under a strict global byte budget $B_{\text{bytes}}$, while preserving full-distribution calibration via an exact **residual probability bucket**—implemented end-to-end with zero CPU-GPU synchronization, single-DMA flat-slab transport, and a fused chunked Triton loss kernel.

### Hyperoptimization Pillars
1. **No Dense Logit Materialization Anywhere**: Both teacher scoring and student loss operate on bounded row tiles ($C \approx 512\text{–}1024$ tokens $\implies \le 256\text{ MB}$ peak temporary logits regardless of $N$ or $V$).
2. **Online-LSE + Raw-Logit Top-$K_{\max}$ on Teacher**: Never materializes full `[B_t, V]` softmax probabilities; computes exact `logsumexp` in 1 pass and runs top-$K_{\max}$ on raw logits (50% less peak teacher VRAM, eliminates full-vocab `exp()` writeback).
3. **Sync-Free Global Adaptive Allocation on GPU**: Solves the global batch budget $\sum_{i=1}^N k_i = B_{\text{entries}}$ in $< 0.2\text{ ms}$ via GPU histogram/binary search + PAVA upper-concave-envelope KL gains + exact deterministic tie-breaking, packing directly into pre-allocated flat slabs with **zero `cudaStreamSynchronize` / `torch.nonzero()` stalls**.
4. **Single-DMA Contiguous Wire Slabs (6 B/entry & 4 B/entry)**: All CSR metadata and payloads live in one 64-byte-aligned contiguous slab (`V1_SOA_I32_F16`: 6 B/entry, 1,500× smaller than dense; optional `V2_PACKED_U32`: 18-bit ID + 14-bit `e5m9` unsigned float = 4 B/entry, **2,200× smaller**).
5. **Overflow-Free Fused Chunked Triton Loss Kernel**: Uses an in-place `-inf` sparse-masking trick to compute exact log-space residual mass $L_{i,\text{res}} = \text{logsumexp}_{v \notin S_i}(z_{i,v})$ with zero lookup tables and zero catastrophic cancellation, plus a **division-free** backward pass bounded in $[-1, 1]$ supporting Forward KL, Reverse KL, and Generalized JSD in one unified kernel.
6. **Overlapped Double-Buffered Async Transport**: Dedicated D2H/H2D CUDA streams + CUDA events + bounded ring buffers hide 100% of the ~0.06–0.24 ms transfer latency behind transformer compute, with pluggable P2P, pinned-host, POSIX SHM, ZMQ, and NVMe disk-cache backends.

---

## 2. Repository & Package Layout

Designed for **dual-target execution**: full PyTorch reference backend (runs & tests natively on macOS CPU/MPS and Linux) with seamless automatic dispatch to custom CUDA/Triton kernels on NVIDIA GPUs.

```text
kiln/
├── pyproject.toml                       # Build config (hatchling/uv), extras: [cuda, triton, trl, dev, bench]
├── README.md
├── PLAN.md                              # This architectural specification
├── src/kiln/
│   ├── __init__.py                      # Public exports: KilnConfig, KilnEncoder, KilnSparseKLLoss, ...
│   ├── config.py                        # KilnConfig dataclass + validation + budget calculators
│   ├── types.py                         # WireFormat enum, Divergence enum, AllocatorPolicy enum
│   ├── format/
│   │   ├── __init__.py
│   │   ├── header.py                    # 64-byte KilnSlabHeader ABI (struct pack/unpack, CRC/magic)
│   │   ├── slab.py                      # KilnSparseBatch & zero-copy flat-slab allocator/slicer
│   │   └── codec_u32.py                 # V2_PACKED_U32 (18-bit id + 14-bit e5m9 float) PyTorch + Triton ops
│   ├── encoder/
│   │   ├── __init__.py
│   │   ├── teacher_scorer.py            # Chunked LM-head + online LSE + raw-logit top-K_max extractor
│   │   ├── allocators.py                # Reference & GPU allocators (kl_greedy, mass, nucleus, entropy, fixed)
│   │   ├── packer.py                    # Sync-free CSR prefix-sum + flat-slab packing + FP16 residual norm
│   │   └── triton_encoder.py            # Fused Triton kernels: online_lse, pava_kl_gains, budget_pack
│   ├── loss/
│   │   ├── __init__.py
│   │   ├── reference.py                 # Exact FP64/FP32 PyTorch reference (fwd/rev KL, JSD, fused CE)
│   │   ├── chunked_autograd.py          # KilnSparseKLFunction (Liger-style chunked GEMM + dH/dW accum)
│   │   ├── triton_sparse_kl.py          # Fused Steps A-F Triton fwd+bwd kernel (V1 & V2 wire formats)
│   │   └── functional.py                # Unified entrypoint kiln_sparse_kl_loss(..., backend="auto")
│   ├── transport/
│   │   ├── __init__.py
│   │   ├── base.py                      # Abstract TransportChannel + TransportTelemetry metrics
│   │   ├── ring_buffer.py               # Bounded lock-free/queue-based slab pool (CPU & CUDA pinned)
│   │   ├── cuda_async.py                # Double-buffered D2H/H2D & NVLink P2P stream/event pipeline
│   │   ├── ipc_shm.py                   # Same-node multi-process zero-copy POSIX /dev/shm transport
│   │   ├── zmq_transport.py             # Multi-node TCP/ZeroMQ raw slab framing
│   │   └── disk_cache.py                # mmap-backed .kiln shard writer/reader for offline distillation
│   ├── trainer/
│   │   ├── __init__.py
│   │   ├── compat.py                    # Tokenizer & vocab alignment verifier (Qwen3-0.6B / 1.7B etc.)
│   │   ├── hooks.py                     # Backbone hidden-state extraction (skips dense lm_head materialization)
│   │   ├── worker.py                    # AsyncTeacherWorker (off-policy batch scorer & on-policy rollout scorer)
│   │   └── trl_trainer.py               # KilnDistillationTrainer (HF Trainer / TRL SFTTrainer compatible)
│   └── utils/
│       ├── profiling.py                 # CUDA event timers, VRAM trackers, stall/bandwidth reporters
│       └── numerics.py                  # Safe log-space helpers, FP16 residual reconciliation
├── tests/
│   ├── conftest.py                      # Fixtures for CPU/MPS/CUDA, synthetic distributions, tiny Qwen
│   ├── test_format_slab.py              # ABI roundtrip, alignment, zero-copy view checks, u14 e5m9 precision
│   ├── test_allocators.py               # Optimality vs CPU priority queue, exact budget <= B, tie-breaking
│   ├── test_loss_numerics.py            # FP64 ref parity, gradcheck, extreme r_i/q_res=1e-8, Fwd/Rev/JSD, T^2
│   ├── test_triton_parity.py            # Bit-level/tol parity between Triton and PyTorch across all shapes
│   ├── test_transport.py                # Backpressure, deadlock freedom, async overlap, SHM/disk roundtrip
│   └── test_trainer_e2e.py              # Tiny Qwen E2E step, tied weights, grad accum, LoRA, tokenizer check
└── benchmarks/
    ├── bench_payload_fidelity.py        # Tier 3: Frozen Qwen3-1.7B KL distortion vs byte budget Pareto curves
    ├── bench_loss_kernel.py             # Tier 2: Triton vs PyTorch vs Fixed-TopK vs Liger (latency, BW, VRAM)
    ├── bench_encoder.py                 # Teacher chunked top-K_max + allocator + pack latency breakdown
    ├── bench_transport_pipeline.py      # Tier 4: Multi-GPU / pinned / P2P throughput, stalls, GPU utilization
    └── eval_distill_qwen3.py            # Tier 5: Qwen3-1.7B -> Qwen3-0.6B end-to-end training & downstream eval
```

---

## 3. Mathematical Specification

### 3.1 Sparse Residual-Bucketed Distribution
For supervised token position $i \in \{1, \dots, N\}$ and temperature $T > 0$:
- Teacher distribution: $p_i = \text{softmax}(z_i^{\text{teacher}} / T)$, sorted descending as $p_{i,(1)} \ge p_{i,(2)} \ge \dots \ge p_{i,(V)}$.
- Retained support of variable size $k_i \in [k_{\min}, K_{\max}]$: $S_i = \{v_{i,1}, \dots, v_{i,k_i}\}$.
- Quantized wire probabilities: $\hat{p}_{i,j} = \text{quant}(p_{i,(j)})$ (`fp16` in V1, `u14` in V2).
- **Exact FP32 Reconciled Residual Mass** (guarantees $\sum_{j=1}^{k_i} \hat{p}_{i,j} + r_i = 1.0$ in FP32 so $D_{\text{KL}} \ge 0$ strictly):
  $$r_i = \max\!\left(0.0,\; 1.0 - \sum_{j=1}^{k_i} \text{fp32}(\hat{p}_{i,j})\right)$$
  *(If FP16 rounding causes $\sum \text{fp32}(\hat{p}_{i,j}) > 1.0$, subtract the excess from $\hat{p}_{i,1}$ in FP32 before final re-quantization or scale down by 1 ULP so $r_i \ge 0$ always holds.)*

### 3.2 Adaptive Byte-Budget Allocation Policies
Given a global batch byte budget $B_{\text{bytes}}$ and $N$ supervised tokens, the exact entry budget is:
$$B_{\text{entries}} = \text{clip}\!\left(\left\lfloor \frac{B_{\text{bytes}} - B_{\text{header+meta}}(N)}{s_{\text{entry}}} \right\rfloor,\; N \cdot k_{\min},\; N \cdot K_{\max}\right)$$
where $B_{\text{header+meta}}(N) = 64 + \text{align}_{64}(4(N+1)) + \text{align}_{64}(4N)$ and $s_{\text{entry}} \in \{6, 4\}$.

All 5 allocators share a unified `allocate_k(top_probs: [N, K_max], vocab_size: int, entry_budget: int) -> k: int32[N]` interface:

| Policy | Objective Optimized | Marginal Score $g_{i,k}$ (for $k \in (k_{\min}, K_{\max}]$) | Global Solver (GPU, $< 0.2\text{ ms}$) |
| :--- | :--- | :--- | :--- |
| **`kl_greedy`** *(primary)* | $\min \sum_i D_{\text{KL}}(p_i \,\|\, \tilde{p}_i^{(k_i)})$ (exact uniform-tail KL distortion) | $\Delta_{\text{KL}}(i, k) = r_i(k) \cdot D_{\text{KL}}\!\left(\text{Bern}\!\left(\frac{p_{i,(k+1)}}{r_i(k)}\right) \,\Big\|\, \text{Bern}\!\left(\frac{1}{V - k}\right)\right)$, smoothed via per-row PAVA upper concave envelope | Exact Lagrangian threshold $\lambda^*$ via binary search / coarse-fine histogram + deterministic tie-break |
| **`mass_threshold`** | $\min \sum_i r_i(k_i)$ (total omitted probability mass) | $p_{i,(k)}$ (already strictly non-increasing) | Exact threshold $\tau^*$ on $p_{i,(k)}$ + tie-break |
| **`nucleus_budget`** | $\min \max_i r_i(k_i)$ (uniform worst-case tail mass) | Cumulative mass $c_{i,k} = \sum_{j=1}^k p_{i,(j)}$ | Binary search single global nucleus $p^* \in (0, 1)$ s.t. $\sum_i k_i(p^*) \le B_{\text{entries}}$ |
| **`entropy_proportional`** | Heuristic allocation $\propto H_{\text{trunc}}(p_i)^\gamma$ | Row entropy $H_i = -\sum_{j=1}^{K_{\max}} p_{i,j}\log p_{i,j} - r_{i,K_{\max}}\log\frac{r_{i,K_{\max}}}{V-K_{\max}}$ | Water-filling projection onto $[k_{\min}, K_{\max}]^N \cap \{\sum k_i = B_{\text{entries}}\}$ |
| **`fixed_topk`** *(baseline)* | Constant support | N/A | $k_i = \lfloor B_{\text{entries}} / N \rfloor$ |

**Exact KL-Gain Identity Proof**:
For the coarsened distribution $\tilde{p}_i^{(k)}$ assigning $p_{i,(j)}$ to $j \le k$ and $r_i(k)/(V-k)$ uniformly to $j > k$, moving $p = p_{i,(k+1)}$ out of the residual mass $r = r_i(k)$ (leaving $r' = r - p$ across $M' = M - 1 = V - k - 1$ tokens) reduces $D_{\text{KL}}(p_i \,\|\, \tilde{p}_i)$ by:
$$\Delta_{\text{KL}}(i, k) = p \log \frac{p}{r / M} + r' \log \frac{r' / M'}{r / M} = r \cdot D_{\text{KL}}\!\left(\text{Bern}\!\left(\frac{p}{r}\right) \,\Big\|\, \text{Bern}\!\left(\frac{1}{M}\right)\right)$$
This is **100% exact** and depends **only** on the already-extracted top-$K_{\max}$ probabilities—requiring zero access to tail probabilities beyond $K_{\max}$.

**Exact Tie-Breaking (Zero Overflow Guarantee)**:
Given threshold $\lambda^*$ where `strict_count = sum(score > lambda*) <= B_entries < sum(score >= lambda*)`:
- Let `rem = B_entries - strict_count`.
- Compute per-row `eq_count[i] = count(score[i, :] == lambda*)` and its exclusive prefix sum `eq_prefix[i]`.
- Row $i$ receives `k[i] = k_min + strict_count[i] + clamp(rem - eq_prefix[i], 0, eq_count[i])`.
- Guarantees $\sum_{i=0}^{N-1} k_i = B_{\text{entries}}$ **exactly**, deterministically, with zero CPU sync.

### 3.3 Coarsened Sparse Divergences & Overflow-Free Gradients
Let raw student logits be $u_i = H_i W^\top + b \in \mathbb{R}^V$, temperature-scaled logits $z_i = u_i / T$, and define:
$$L_{i,S} = \text{logsumexp}_{v \in S_i}(z_{i,v}), \qquad L_{i,\text{res}} = \text{logsumexp}_{v \notin S_i}(z_{i,v}), \qquad L_i = \text{logaddexp}(L_{i,S}, L_{i,\text{res}})$$
Then $q_{i,v} = \exp(z_{i,v} - L_i)$ and $\log q_{i,\text{res}} = L_{i,\text{res}} - L_i$ (**exact to full FP32 precision with zero catastrophic cancellation**).

With Hinton $T^2$ loss scaling ($\mathcal{L}_i = T^2 D(p_i \| q_i)$), by chain rule $\frac{\partial \mathcal{L}_i}{\partial u_{i,v}} = T \frac{\partial D}{\partial z_{i,v}}$:

1. **Forward KL**: $D_{\text{fwd}} = \sum_{v \in S_i} p_{i,v} \log \frac{p_{i,v}}{q_{i,v}} + r_i \log \frac{r_i}{q_{i,\text{res}}}$
   $$\frac{\partial D_{\text{fwd}}}{\partial z_{i,v}} = \begin{cases} \exp(z_{i,v} - L_i) - p_{i,v} & v \in S_i \\ \exp(z_{i,v} - L_i) - r_i \cdot \exp(z_{i,v} - L_{i,\text{res}}) & v \notin S_i \end{cases}$$
   > **Critical Numerical Property**: For every $v \notin S_i$, $z_{i,v} \le L_{i,\text{res}} \le L_i$, so BOTH exponentials lie strictly in $[0, 1]$. The gradient is **completely division-free**, unconditionally bounded in $[-1, 1]$, and immune to $q_{i,\text{res}} \to 0$ overflow!

2. **Reverse KL** *(on-policy distillation)*: $D_{\text{rev}} = \sum_{v \in S_i} q_{i,v} \log \frac{q_{i,v}}{p_{i,v}} + q_{i,\text{res}} \log \frac{q_{i,\text{res}}}{\max(r_i, \epsilon)}$
   Let $g_v = (z_{i,v} - L_i) - \log p_{i,v}$ ($v \in S_i$), $g_{\text{res}} = (L_{i,\text{res}} - L_i) - \log \max(r_i, \epsilon)$, and $\bar{g}_i = D_{\text{rev}}$:
   $$\frac{\partial D_{\text{rev}}}{\partial z_{i,v}} = \begin{cases} q_{i,v} (g_v - \bar{g}_i) & v \in S_i \\ q_{i,v} (g_{\text{res}} - \bar{g}_i) & v \notin S_i \end{cases}$$

3. **Generalized JSD** ($\lambda \in (0, 1)$, mixture $m = \lambda p + (1-\lambda) q$):
   $$\text{JSD}_\lambda = \lambda D_{\text{KL}}(p \| m) + (1-\lambda) D_{\text{KL}}(q \| m)$$
   For $v \notin S_i$, $\frac{\partial \text{JSD}_\lambda}{\partial z_{i,v}}$ retains the exact same rank-1 form $\eta_i \cdot q_{i,v} - \zeta_i \cdot \exp(z_{i,v} - L_{i,\text{res}})$ where $\eta_i, \zeta_i$ are scalars per row!

4. **Optional Fused Hard-Label CE**: When `ce_alpha > 0` and target label $y_i \neq -100$, total loss is $(1 - \alpha)\mathcal{L}_{\text{KD}} + \alpha (L_i^{(1)} - u_{i, y_i})$ (when $T=1$, reuses $L_i$ directly at **zero extra passes**; when $T \neq 1$, accumulates $L_i^{(1)}$ alongside $L_i^{(T)}$ in the same Step C pass!).

---

## 4. Binary Wire Format & Flat-Slab Memory Layout

Every batch of compressed teacher targets is stored in **one contiguous, 64-byte-aligned flat byte buffer** (`uint8[total_bytes]`). This enables single-call `cudaMemcpyAsync`, zero-copy POSIX SHM/mmap views, and zero serialization overhead.

### 4.1 64-Byte `KilnSlabHeader` ABI (Little-Endian)
```text
Offset  Size  Type     Field
0       4     char[4]  magic            ("KILN")
4       2     uint16   version          (1)
6       1     uint8    wire_format      (1 = V1_SOA_I32_F16, 2 = V2_PACKED_U32)
7       1     uint8    flags            (bit0: has_seq_id, bit1: sorted_desc)
8       4     uint32   num_tokens       (N: supervised token positions in batch)
12      4     uint32   total_entries    (M = row_offsets[N] <= B_entries)
16      4     uint32   vocab_size       (V, validated against student vocab)
20      4     float32  temperature      (T used when encoding teacher probs)
24      8     uint64   batch_id         (monotonic sequence ID for async matching)
32      4     uint32   off_row_offsets  (byte offset, 64B aligned)
36      4     uint32   off_residuals    (byte offset, 64B aligned)
40      4     uint32   off_payload_a    (token_ids in V1; packed_u32 in V2; 64B aligned)
44      4     uint32   off_payload_b    (probs_fp16 in V1; 0 in V2; 64B aligned)
48      4     uint32   total_bytes      (exact valid wire length for DMA)
52      4     uint32   k_max_actual     (max_i k_i, lets loss kernel pick fast register path)
56      8     uint64   reserved         (0 / optional xxhash64 checksum in debug mode)
```

### 4.2 Wire Formats & Compression Math
- **`V1_SOA_I32_F16` (Default — Exact Spec Match, 6 B/entry)**:
  - `row_offsets`: `int32[N + 1]` (4 B/row)
  - `residual_mass`: `float32[N]` (4 B/row)
  - `token_ids`: `int32[M]` (4 B/entry, 4B aligned, coalesced loads)
  - `probs`: `float16[M]` (2 B/entry, 10-bit mantissa vs BF16's 7-bit)
  - For $N=29,696, \bar{k}=32$: **5.94 MB** (**1,518× smaller** than 9.02 GB dense BF16 logits for Qwen3).
- **`V2_PACKED_U32` (Hyper-Compact Mode for $V \le 262,144$, 4 B/entry)**:
  - Single array `packed: uint32[M]` where:
    - Bits `[31:14]` (18 bits): `token_id` ($0 \dots 262,143$, covers Qwen3's $151,936$!)
    - Bits `[13:0]` (14 bits): unsigned float `u14` (`e5m9`, bias 31, zero sign bit) covering $[2^{-30}, 1.0]$ with 9-bit mantissa (~0.19% relative error — *wider* sub-1.0 normal range than FP16!).
    - **3-instruction Triton decode**:
      ```python
      token_id = packed >> 14
      u14 = packed & 0x3FFF
      exp_u5 = u14 >> 9
      mant_u9 = u14 & 0x1FF
      fp32_bits = tl.where(exp_u5 == 0, 0, ((exp_u5 + 96) << 23) | (mant_u9 << 14))
      prob = fp32_bits.to(tl.float32, bitcast=True)
      ```
  - For $N=29,696, \bar{k}=32$: **4.04 MB** (**2,232× smaller** than dense BF16 logits, 33% less HBM & PCIe traffic than V1!).

---

## 5. Component-by-Component Hyperoptimized Architecture

### Component 1 & 2: Teacher Chunked Scorer, Adaptive Encoder & Sync-Free Packer

```text
Teacher Hidden States H_sup [N, D] (only supervised tokens, prompt/pad pre-compacted)
  │
  ▼  Loop over row tiles of size B_t (e.g. 1024; peak logits tile <= 311 MB)
  ├─ 1. Z_tile = H_tile @ W_teacher.T              (cuBLAS Tensor Core GEMM)
  ├─ 2. L_tile = triton_online_lse(Z_tile, inv_T)  (1-pass FP32 LSE, no softmax tensor!)
  ├─ 3. top_z, top_ids = torch.topk(Z_tile, K_max, dim=-1, sorted=True)
  └─ 4. top_probs[tile] = exp(top_z * inv_T - L_tile[:, None])  (only [B_t, K_max]!)
  │
  ▼  Global Batch Adaptive Allocation over [N, K_max] (~12 MB total, fits in GPU L2!)
  ├─ 5. triton_pava_marginal_scores(top_probs, V)  -> scores[N, K_max] (monotone non-increasing)
  ├─ 6. triton_global_threshold(scores, B_entries) -> lambda*, strict_k[N], eq_k[N]
  │      (32-iter parallel FP32 bit-space binary search or 2-pass 256-bin radix histogram; < 80 us!)
  ├─ 7. triton_tiebreak_prefix_sum(strict_k, eq_k, B_entries) -> row_offsets[N+1] (exact sum = B_entries)
  └─ 8. triton_pack_slab(top_ids, top_probs, row_offsets, slab_ptr)
         ├─ Quantizes probs (FP16 or u14)
         ├─ Computes exact reconciled FP32 residual_mass[i] = max(0, 1 - sum(fp32(q_p)))
         └─ Writes directly into pre-allocated flat slab (ZERO cudaMalloc, ZERO CPU sync!)
```

**Key Systems Properties**:
- **Zero Host Synchronization**: `row_offsets`, `residual_mass`, `token_ids`, and `probs` are all written into a pre-sized slab of `slab_size(N, B_entries)` bytes on GPU. The host never calls `.item()` or `torch.nonzero()`.
- **CUDA Graph Compatible**: Every kernel launch has static grid/buffer shapes determined solely by `(N, B_entries)`!
- **Teacher Throughput Option**: Supports `torch.inference_mode()` + `bf16` + optional `torch.compile` on teacher transformer layers, and optional FP8/INT8 teacher weights (e.g., `bitsandbytes`/TorchAO) without touching the encoder API.

---

### Component 3: Asynchronous Transport & Overlapped Execution

```text
[Teacher GPU / Process]                      [Bounded Ring Buffer (Q slots)]            [Student GPU / Process]
  Compute Stream (S_t)                         Slot 0..Q-1 (Pinned RAM / SHM / P2P)       Prefetch Stream (S_h2d)
    ├─ Forward + Encode -> GPU Staging[p%2]                                               Compute Stream (S_s)
    └─ Record ev_encode[p%2]                                                                │
  Transfer Stream (S_d2h)                                                                   │
    ├─ wait_event(ev_encode[p%2])                                                           │
    ├─ Acquire free_slot (backpressure!)                                                    │
    ├─ Single DMA: GPU Staging -> Slot[s]   ──► ready_queue.put((s, ev_d2h)) ──►            ├─ S_h2d: wait_event(ev_d2h)
    └─ Record ev_d2h                                                                        ├─ S_h2d: Single DMA Slot[s] -> Student Staging[c%2]
                                                                                            ├─ S_h2d: Record ev_h2d[c%2], release Slot[s] -> free_slots
                                                                                            ├─ S_s:   wait_event(ev_h2d[c%2]) (0 ms stall!)
                                                                                            └─ S_s:   Student Fwd + Fused Kiln Loss + Bwd
```

**Supported Transport Backends (all speaking identical `KilnSlabHeader` binary buffers)**:
1. **`PinnedRingBuffer` (Default Single-Node Multi-GPU or Colocated)**: Pre-allocated `torch.empty(..., pin_memory=True)` ring of $Q$ slots (default $Q = 4$, total host RAM $\approx 25\text{ MB}$!), overlapped via dedicated D2H and H2D CUDA streams.
2. **`CudaP2PRingBuffer` (NVLink / PCIe P2P Direct)**: Auto-selected when `torch.cuda.can_device_access_peer(teacher_dev, student_dev)` is true — skips host RAM entirely via `cudaMemcpyPeerAsync` into a $Q$-slot ring on the student GPU!
3. **`ShmIpcTransport` (Multi-Process Same-Node)**: Zero-copy POSIX `multiprocessing.shared_memory` ring buffer + `multiprocessing.Queue` of `(slot_idx, valid_bytes)` descriptors; avoids Python GIL contention between teacher and student processes.
4. **`ZmqTransport` (Multi-Node)**: Zero-copy `pyzmq` `PUSH`/`PULL` framing raw slab memoryviews over TCP/RDMA.
5. **`DiskSlabCache` (Offline Multi-Epoch Distillation)**: Append-only `.kiln` shard files + index table, memory-mapped (`mmap`) with sequential prefetching so teacher only runs once per dataset.

**Built-in Telemetry (`TransportTelemetry`)**:
- Tracks rolling `teacher_step_ms`, `encode_ms`, `d2h_ms`, `h2d_ms`, `student_wait_ms` (empty-queue stalls), `teacher_wait_ms` (full-queue backpressure), `queue_depth`, `bytes_per_batch`, and `effective_gbps`.

---

### Component 4: Fused Chunked Triton Distillation Loss Kernel

#### Outer Autograd Engine (`KilnSparseKLFunction`)
Mimics Liger Kernel's memory-optimal chunked forward+backward architecture so `[N, V]` logits NEVER exist simultaneously:
1. Choose row chunk size $C = \text{clip}(\lfloor \text{chunk\_bytes} / (2 V) \rfloor,\; 128,\; 2048)$ (default `chunk_bytes = 256 MB` $\implies C \approx 880 \to 512\text{ or }1024$ for Qwen3).
2. Pre-allocate **one** reusable temporary buffer `Z_buf: [C, V]` in `H.dtype` (BF16/FP16), `dH: [N, D]`, and `dW_acc: [V, D]` in FP32 (only if `W.requires_grad`).
3. For each chunk $c = [i_0, i_1)$ of length $C_c \le C$:
   - `Z_c = Z_buf[:C_c]`
   - `torch.matmul(H[i_0:i_1], W.T, out=Z_c)` (+ optional bias)
   - Launch **one fused Triton kernel** `triton_sparse_kl_fwd_bwd_kernel` on `Z_c` and the CSR slice `[i_0:i_1]`:
     - Computes per-row loss `losses[i_0:i_1]` (FP32) AND overwrites `Z_c` **in-place** with `dZ_c = dL / d(Z_c)`!
   - If `H.requires_grad`: `dH[i_0:i_1] = dZ_c @ W`
   - If `W.requires_grad`: `dW_acc.addmm_(dZ_c.T, H[i_0:i_1])` (accumulated in FP32 to prevent BF16 underflow across chunks!)
4. Return `loss = losses.sum() * norm_factor` (`mean` or `sum`). Save `(dH, dW, dbias)` for `backward()`, where `backward(grad_output)` simply scales by `grad_output` (no-op if `grad_output == 1.0`!).

#### Inner Fused Triton Kernel (`triton_sparse_kl_fwd_bwd_kernel`, Steps A–F)
Grid: `1D` of size `C_c` (1 program per supervised row $i$; autotuned `BLOCK_V in {2048, 4096, 8192}`, `num_warps in {4, 8, 16}`).

```text
Per Row Program (pid = row i in chunk):
  start = row_offsets[i],  k_i = row_offsets[i+1] - start,  r_i = residual_mass[i]

  [Step A] Gather Sparse Support (k_i elements -> registers if k_max_actual <= 256, else L2 scratch)
           v_j = token_ids[start + j],  p_j = decode_prob(probs[start + j])
           z_s[j] = Z_c[i, v_j] * inv_T
           L_S = logsumexp(z_s[0..k_i-1])

  [Step B] In-Place Sparse Masking (k_i L2-cached writes)
           Z_c[i, v_j] = -inf   for j in 0..k_i-1

  [Step C] Coalesced Vocab Scan 1 (tiles of BLOCK_V across 0..V, ZERO branches / ZERO lookups!)
           L_res = online_logsumexp(Z_c[i, :] * inv_T)   # Exact over v not in S_i!
           L_full = logaddexp(L_S, L_res)                # Exact over all v in 0..V!
           log_q_res = L_res - L_full                    # Zero catastrophic cancellation!
           Compute exact row loss L_i (Forward KL / Reverse KL / JSD + optional fused CE)

  [Step D] Row Gradient Coefficients (scalars in registers)
           Forward KL:  scale_q = T * norm,  scale_res = T * norm * r_i
           Reverse KL:  tail_coef = T * norm * (g_res - g_bar)
           JSD:         exact scalar (eta_i, zeta_i)

  [Step E] Coalesced Vocab Scan 2 (in-place dZ_c overwrite across 0..V)
           z = Z_c[i, v] * inv_T
           Forward KL:  dZ_c[i, v] = scale_q * exp(z - L_full) - scale_res * exp(z - L_res)
                        (For v in S_i, z = -inf => exp(-inf) = 0; unconditionally in [-1, 1]!)

  [Step F] Sparse Support Gradient Scatter (k_i L2-cached writes)
           Forward KL:  dZ_c[i, v_j] = T * norm * (exp(z_s[j] - L_full) - p_j)
           (+ optional 1-element CE subtraction at dZ_c[i, label_i])
```

**Bandwidth & Latency Analysis (Qwen3 `V = 151,936`, `C = 1024`)**:
- Total HBM traffic of Steps A–F: `~3 * C * V * 2 B` $\approx 933\text{ MB}$.
- On H100 (3.35 TB/s) $\approx \mathbf{0.35\text{ ms}}$; on A100 (2.0 TB/s) $\approx \mathbf{0.55\text{ ms}}$ — completely dominated by the unavoidable cuBLAS LM-head GEMMs!
- Peak temporary logit memory: **311 MB** (constant w.r.t. $N$), vs **18.04 GB** for dense PyTorch forward+backward at $N = 29,696$.

---

### Component 5: Hugging Face TRL-Compatible Trainer Integration

1. **Tokenizer & Model Preflight (`verify_tokenizer_compatibility`)**:
   - Verifies `student_tok.vocab_size == teacher_tok.vocab_size`, full `get_vocab()` SHA-256 identity, `eos_token_id`/`pad_token_id` alignment, and checks `model.config.tie_word_embeddings` (critical for Qwen3-0.6B/1.7B!).
2. **Zero-Logit-Materialization Backbone Extraction (`extract_hidden_states`)**:
   - Calls `base_model(input_ids=..., attention_mask=..., use_cache=False).last_hidden_state` directly (supporting `Qwen3ForCausalLM`, `Qwen2ForCausalLM`, `LlamaForCausalLM`, PEFT/LoRA wrappers, and DDP/FSDP), completely bypassing `lm_head(hidden_states)`.
   - Performs exact causal next-token alignment:
     `H_shift = H[:, :-1, :]`, `labels_shift = labels[:, 1:]`, `mask = labels_shift != -100`.
   - Compacts to supervised tokens ONLY (`H_sup = H_shift[mask]` of shape `[N_sup, D]`) before both teacher encoding and student loss!
3. **`KilnDistillationTrainer(transformers.Trainer)`** (drop-in compatible with TRL's `SFTConfig` / dataset formatting):
   - Supports **Off-Policy Distillation** (teacher async worker prefetches next $Q$ dataloader batches ahead of student training step, matched via monotonic `batch_id`!).
   - Supports **On-Policy Distillation** (student generates trajectories via `generate()` / vLLM hook $\to$ async teacher scores student-generated tokens $\to$ Reverse-KL / JSD fused update!).
   - Clean lifecycle hooks (`on_train_begin` starts teacher worker & prefills ring buffer; `on_train_end` cleanly drains/joins threads & closes SHM/ZMQ handles; exception-safe teardown so workers never hang!).

---

## 6. Phased Implementation Roadmap & Exit Gates

| Phase | Scope & Deliverables | Verification Exit Gate |
| :--- | :--- | :--- |
| **Phase 0: Scaffolding & Contracts** | `pyproject.toml`, `KilnConfig`, `types.py`, `KilnSlabHeader` (64B ABI), `KilnSparseBatch` flat-slab layout, `V2_PACKED_U32` (`u14 e5m9`) codec. | 100% unit tests passing on CPU/MPS: header roundtrip, 64B alignment, zero-copy views, `u14` max rel error $< 0.25\%$ on $[10^{-9}, 1]$. |
| **Phase 1: Reference Math & Loss Engine** | `loss/reference.py` (exact FP64/FP32 Fwd KL, Rev KL, JSD, fused CE), `loss/chunked_autograd.py` (Liger-style chunked GEMM + Steps A–F PyTorch backend). | `torch.autograd.gradcheck` passes in FP64; exact match vs dense when $k_i = V$; stable under $q_{i,\text{res}} = 10^{-8}$ and $r_i = 0$; $T^2$ gradient scaling verified. |
| **Phase 2: Adaptive Encoder & Allocators** | `encoder/allocators.py` (all 5 policies including PAVA `kl_greedy` + exact tie-breaker), `encoder/teacher_scorer.py` (chunked LM-head + online LSE + raw top-$K_{\max}$), `encoder/packer.py`. | GPU/vectorized allocators match CPU priority-queue oracle within $10^{-5}$ KL; $\sum k_i \le B_{\text{entries}}$ strictly guaranteed across 1,000 adversarial edge cases; FP16 residual sum $= 1.000000$. |
| **Phase 3: Hyperoptimized Triton Kernels** | `loss/triton_sparse_kl.py` (Steps A–F fused kernel, V1 & V2 codecs, autotuning), `encoder/triton_encoder.py` (fused online LSE, PAVA KL gains, global threshold + sync-free slab pack). | Triton vs PyTorch reference parity (`rtol=1e-4` FP32, `rtol=1e-2` BF16) across all divergences & wire formats; zero `cudaStreamSynchronize` verified via `torch.cuda.set_sync_debug_mode("error")`! |
| **Phase 4: Async Transport Layer** | `PinnedRingBuffer`, `CudaP2PRingBuffer`, `ShmIpcTransport`, `ZmqTransport`, `DiskSlabCache`, `TransportTelemetry`. | Zero-deadlock stress tests (fast producer / slow consumer & vice versa); overlapped H2D hides $> 95\%$ transfer time on GPU; bit-exact slab roundtrip across all 5 transports. |
| **Phase 5: TRL Trainer & Qwen3 Integration** | `compat.py` tokenizer verifier, `hooks.py` no-logit backbone extractor, `AsyncTeacherWorker`, `KilnDistillationTrainer` (off-policy + on-policy), LoRA/grad-accum/tied-weight support. | End-to-end training smoke test on synthetic tiny-Qwen (CPU/MPS) AND `Qwen/Qwen3-0.6B` + `Qwen/Qwen3-1.7B` (CUDA) confirming loss decrease, zero dense `[N, V]` allocations, and clean worker shutdown. |
| **Phase 6: Benchmarking & Quality Evaluation** | All 5 benchmark scripts (`benchmarks/*.py`) comparing B0–B3 vs K1–K4, generating reproducible JSON/CSV metrics and Pareto/throughput/VRAM reports. | Reproducible benchmark report demonstrating: payload compression, VRAM reduction, kernel throughput vs fixed top-$k$/Liger, stall reduction, and downstream Qwen3-0.6B quality parity/gains. |

---

## 7. Benchmarking & Evaluation Matrix

### Baselines vs `kiln` Configurations
| ID | Method | Purpose |
| :--- | :--- | :--- |
| **B0** | Dense BF16 PyTorch KD (`F.kl_div`) | Memory wall / OOM cliff reference |
| **B1** | Chunked Dense KD (Liger-style) | Strong memory-efficient dense baseline + oracle quality ceiling |
| **B2** | Fixed Top-$K$ (Padded `[N, K]` + PyTorch loss) | Standard framework baseline (TRL/verl) at identical byte budget |
| **B3** | Fixed Top-$K$ + `kiln` Fused Triton Kernel | Ablation isolating Triton kernel speed from adaptive allocation quality |
| **K1** | `kiln` Adaptive `kl_greedy` (`V1_SOA_I32_F16`) | Primary proposed method (6 B/entry) |
| **K2** | `kiln` Adaptive `kl_greedy` (`V2_PACKED_U32`) | Hyper-compressed proposed method (4 B/entry) |
| **K3** | `kiln` Adaptive `mass_threshold` (`V1_SOA_I32_F16`) | L1 tail-mass minimization comparison |
| **K4** | `kiln` Adaptive `nucleus_budget` (`V1_SOA_I32_F16`) | Minimax worst-case tail-mass comparison |

### Target Engineering Metrics
1. **Information Fidelity (Frozen Qwen3-1.7B)**: Exact KL distortion $D_{\text{KL}}(p \| \tilde{p})$ & retained mass across byte budgets $\{64, 128, 200, 384, 768\}\text{ B/token}$ on math, code, and general text.
2. **Loss Kernel Performance**: Latency (ms), effective HBM GB/s, peak VRAM (MB) across $N \in \{1024 \dots 29696\}$, $\bar{k} \in \{8 \dots 128\}$; verify variable-length CSR overhead $< 5\%$ vs fixed-width B3.
3. **End-to-End Systems Throughput**: Supervised tokens/sec, bytes transferred/batch, student stall % vs queue depth $Q \in \{1, 2, 4, 8\}$ across pinned, P2P, and disk-cached transports.
4. **Student Quality (`Qwen/Qwen3-1.7B` $\to$ `Qwen/Qwen3-0.6B`)**: Matched byte-budget distillation evaluating full-vocab KL to teacher, validation perplexity, and downstream accuracy (GSM8K / ARC-Challenge).

---

## 8. Engineering Risks & Mitigations

| Risk | Impact | Concrete Mitigation |
| :--- | :--- | :--- |
| **PyTorch `torch.topk` latency at $K_{\max} = 256, V = 151,936$** | Could dominate teacher encoding time | Benchmark `torch.topk` first; if $> 20\%$ of teacher step, add two-stage Triton block-top-$k$ fused with online LSE in `triton_encoder.py`. |
| **Extreme $k_i$ skew causing SM load imbalance** | Straggler warps in Triton Steps A/B/F | $K_{\max} \le 512$ keeps Steps A/B/F $< 2\%$ of Steps C/E ($V = 151,936$); every row does identical $O(V)$ work in Steps C/E, so warps stay naturally balanced! |
| **Tied `embed_tokens` / `lm_head` weights under FSDP** | Gradient corruption or extra all-gather | Pass `lm_head.weight` directly as an autograd input to `KilnSparseKLFunction` so PyTorch/FSDP backward hooks fire cleanly without custom weight mutation. |
| **Catastrophic cancellation or `Inf` in residual KL** | Training divergence / NaN loss | Direct `-inf` mask computes exact $L_{i,\text{res}}$; Forward KL backward is division-free ($\in [-1, 1]$); Reverse KL floors $r_i \ge \epsilon$ and skips $r_i = 0$ terms cleanly. |
| **Multi-process deadlock on exception** | Hung GPU training jobs | Sentinel poison-pill messages + `try/finally` worker teardown + bounded `get(timeout=...)` with health-check heartbeat. |
| **Development on macOS vs Benchmarking on CUDA** | Slow iteration loop | Strict backend abstraction (`backend="pytorch" | "triton"`): 100% of math, format, allocator, transport, and trainer tests run locally on Mac CPU/MPS; Triton & multi-GPU benchmarks run cleanly on Linux/CUDA. |
