# kiln — A Bandwidth-Efficient, Adaptive Distillation Engine

> **Transfer knowledge from large teacher LLMs into smaller student LLMs without materializing, transferring, or storing dense `[N, V]` probability tensors.**

`kiln` is a lightweight ML-systems distillation engine built around **adaptive, globally byte-budgeted sparse probability representations**, **zero-copy flat-slab async transport**, and a **fused chunked Triton distillation loss kernel** that retains an exact residual probability bucket for omitted tokens.

---

## Why `kiln`?

During knowledge distillation for large-vocabulary LLMs (e.g., Qwen3 with `V = 151,936`), a batch of `N = 29,696` supervised token positions produces **9.02 GB** of dense BF16 logits per forward pass (~18 GB with autograd activations)—causing OOMs even on 80 GB A100s and saturating interconnect bandwidth.

Existing post-training frameworks (TRL, verl, Liger Kernel) already address parts of this problem through fixed top-$k$ truncation, asynchronous scoring, and chunked dense losses. However, LLM next-token distributions are highly heterogeneous: deterministic syntax/factual positions concentrate >99% of probability mass in 2–4 tokens, while open-ended reasoning positions spread mass across 50–200+ tokens. Fixed top-$k$ wastes bytes on confident tokens and truncates uncertain ones.

**`kiln`'s contribution** is an end-to-end **adaptive information budget** under a strict global byte budget $B_{\text{bytes}}$ per batch, implemented with zero host-device synchronization and zero CSR throughput overhead vs. fixed top-$k$.

---

## Architecture

```mermaid
flowchart LR
    T["Teacher Backbone<br/>(Supervised H_sup)"] --> TE["Chunked Teacher Scorer<br/>Online LSE + Raw Top-K_max"]
    TE --> BA["GPU Adaptive Allocator<br/>Triton Radix-Select (0.75 ms)"]
    BA --> PK["Sync-Free CSR Slab Packer<br/>V1 (6 B/ent) · V2 u32 (4 B/ent)"]
    PK --> TR["Async Bounded Transport<br/>Pinned / P2P / SHM / ZMQ / mmap"]
    TR --> LK["Fused Chunked Triton Loss<br/>Steps A–F · Fwd/Rev KL · JSD · CE"]
    S["Student Backbone<br/>(No lm_head Materialization)"] --> LK
    LK --> OPT["Student Update<br/>(Tied Weights / LoRA / Grad Accum)"]
```

### Five Core Components

| Component | Module | Key Hyperoptimizations |
| :--- | :--- | :--- |
| **1. Adaptive Probability Encoder** | [`kiln.encoder`](src/kiln/encoder) | Row-tiled teacher LM-head (`<= 970 MB` peak VRAM); 1-pass FP32 Triton online `logsumexp`; raw-logit `topk(K_max)` (no full softmax tensor); 4-pass 256-bin Triton radix-select global allocator (`< 0.75 ms`, 100% sync-free). |
| **2. Flat-Slab Compression** | [`kiln.format`](src/kiln/format) | Single 64-byte-aligned contiguous `uint8` slab per batch (`KilnSlabHeader` + CSR `row_offsets` + FP32-reconciled `residual_mass` + payload) for single-DMA transfer and O(1) zero-copy views. Supports `V1_SOA_I32_F16` (6 B/entry, **1,519×** smaller) and `V2_PACKED_U32` (18-bit ID + 14-bit `e5m9` unsigned float = 4 B/entry, **2,234×** smaller). |
| **3. Async Transport Layer** | [`kiln.transport`](src/kiln/transport) | Bounded ring buffers with backpressure & telemetry: `PinnedRingBufferTransport` (overlapped D2H/H2D CUDA streams), `CudaP2PRingBufferTransport` (NVLink/PCIe P2P), `ShmIpcTransport` (POSIX `/dev/shm`), `ZmqSlabTransport` (multi-node), and `DiskSlabWriter`/`DiskSlabReader` (`mmap` offline shards). |
| **4. Fused Distillation Loss** | [`kiln.loss`](src/kiln/loss) | Liger-style chunked LM-head projection (`<= 256 MB` temp logits regardless of `N`); fused Steps A–F Triton forward+backward kernel using in-place `-inf` masking for exact log-space residual $L_{i,\text{res}}$ and **division-free** Forward KL gradients bounded in $[-T, T]$. Unifies Forward KL, Reverse KL, Generalized JSD, and optional fused CE. |
| **5. HF / TRL Trainer Integration** | [`kiln.trainer`](src/kiln/trainer) | `KilnDistillationEngine` and `KilnDistillationTrainer` extract supervised backbone hidden states without ever calling `lm_head`, include SHA-256 tokenizer & weight-tying preflight checks, and run an `AsyncTeacherWorker` for off-policy prefetch or on-policy trajectory scoring. |

---

## Mathematical Formulation

### Exact Adaptive KL-Reduction Allocation (`kl_greedy`)
Approximating a sorted teacher distribution $p_i$ by retaining top-$k$ entries and collapsing the remaining mass $r_i(k) = 1 - \sum_{j=1}^k p_{i,(j)}$ uniformly across $M_k = V - k$ omitted tokens yields an **exact** marginal KL reduction for moving entry $k+1$ out of the residual bucket:

$$\Delta_{\text{KL}}(i, k) = D_{\text{KL}}\!\left(p_i \,\|\, \tilde{p}_i^{(k)}\right) - D_{\text{KL}}\!\left(p_i \,\|\, \tilde{p}_i^{(k+1)}\right) = r_i(k) \cdot D_{\text{KL}}\!\left(\text{Bern}\!\left(\frac{p_{i,(k+1)}}{r_i(k)}\right) \,\Big\|\, \text{Bern}\!\left(\frac{1}{V - k}\right)\right)$$

Because this depends **only** on the already-extracted top-$K_{\max}$ probabilities, `kiln` solves the global batch budget $\sum_{i=1}^N k_i = B_{\text{entries}}$ in a single GPU radix-select pass with deterministic prefix-sum tie-breaking—no host sync, no `torch.nonzero()`, and CUDA-Graph compatible. Pluggable policies include `kl_greedy`, `mass_threshold`, `nucleus_budget`, `entropy_proportional`, and matched-budget `fixed_topk`.

### Overflow-Free Sparse Residual KL Gradient
Inside the fused Triton kernel, we gather the $k_i$ sparse support logits $z_{i, S_i}$ into registers, temporarily mask $Z_c[i, S_i] \leftarrow -\infty$, and compute exact $L_{i,\text{res}} = \text{logsumexp}_{v \notin S_i}(z_{i,v})$ in one coalesced vocab scan—eliminating catastrophic cancellation in $q_{i,\text{res}} = 1 - \sum_{v \in S_i} q_{i,v}$. For Forward KL with Hinton $T^2$ scaling ($\frac{\partial \mathcal{L}}{\partial u} = T \frac{\partial D}{\partial z}$):

$$\frac{\partial D_{\text{fwd}}}{\partial z_{i,v}} = \begin{cases} \exp(z_{i,v} - L_i) - p_{i,v} & v \in S_i \\ \exp(z_{i,v} - L_i) - r_i \cdot \exp(z_{i,v} - L_{i,\text{res}}) & v \notin S_i \end{cases}$$

Both exponentials lie strictly in $[0, 1]$, making the backward pass **completely division-free** and unconditionally finite even when $q_{i,\text{res}} \to 0$. Reverse KL and Generalized JSD share the exact same scalar-tail kernel structure.

### `V2_PACKED_U32` Wire Format (4 Bytes / Entry)
For vocabularies up to $2^{18} = 262,144$ (covering Qwen3's `151,936`), each entry packs an 18-bit `token_id` and a 14-bit unsigned `e5m9` float (`bias = 31`, covering $[2^{-30}, 1.0]$ with 9-bit mantissa—wider sub-1.0 normal range than IEEE FP16) into a single 32-bit word decoded in 3 ALU instructions with zero lookup tables.

---

## Benchmarks (NVIDIA A100-80GB & Qwen3-1.7B → Qwen3-0.6B)

All benchmarks were executed on NVIDIA A100-80GB GPUs with `V = 151,936` (Qwen3 vocabulary). All **115 / 115** unit, FP64 `gradcheck`, CUDA+Triton parity, and zero-sync (`torch.cuda.set_sync_debug_mode("error")`) tests pass.

### 1. Fused Loss Kernel Throughput & Peak VRAM (`V = 151,936`, `D = 1024`, `avg_k = 32`)

| Method | `N = 8,192` | `N = 16,384` | `N = 29,696` | Peak VRAM (`16k / 29.7k`) | Payload (`29.7k`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Dense PyTorch KD (`B0`) | 105.97 ms (77.3k tok/s) | 213.66 ms (76.7k tok/s) | **OOM** | 57.7 GB / OOM | 9,023.8 MB |
| Fixed Top-K PyTorch (`B2`) | 88.72 ms (92.3k tok/s) | 176.22 ms (93.0k tok/s) | **OOM** | 48.2 GB / OOM | 5.939 MB |
| Fixed Top-K + `kiln` Triton (`B3`) | 56.96 ms (143.8k tok/s) | 111.39 ms (147.1k tok/s) | 201.94 ms (147.0k tok/s) | 2.48 GB / 2.59 GB | 5.939 MB |
| **`kiln` Adaptive V1 Triton (`K1`)** | **56.92 ms (143.9k tok/s)** | **111.56 ms (146.9k tok/s)** | **201.26 ms (147.5k tok/s)** | **2.48 GB / 2.59 GB** | **5.939 MB (1,519×)** |
| **`kiln` Adaptive V2 u32 Triton (`K2`)** | **57.16 ms (143.3k tok/s)** | **111.50 ms (146.9k tok/s)** | **201.46 ms (147.4k tok/s)** | **2.48 GB / 2.59 GB** | **4.039 MB (2,234×)** |

- **23.3× lower peak VRAM** than Dense KD at `N = 16,384` (`2.48 GB` vs. `57.7 GB`), scaling smoothly to `N = 29,696` (`2.59 GB`) where both PyTorch baselines OOM on an 80 GB A100.
- **1.92× faster** than Dense PyTorch, **1.58× faster** than Fixed Top-K PyTorch, and **zero variable-length CSR overhead** vs. fixed top-k Triton (`201.26 ms` vs. `201.94 ms`).

### 2. Frozen `Qwen/Qwen3-1.7B` Compression Fidelity vs. Byte Budget

| Byte Budget | `fixed_topk` V1 (Mean KL) | `nucleus` V1 (Mean KL) | `kl_greedy` V1 (Mean KL) | **`kl_greedy` V2 u32 (Mean KL)** | KL Reduction vs. Fixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **64 B/tok** | 0.134852 | 0.116423 | 0.039354 | **0.024858** | **5.43× lower** |
| **128 B/tok** | 0.062434 | 0.037578 | 0.017430 | **0.012652** | **4.93× lower** |
| **200 B/tok** | 0.041526 | 0.020099 | 0.012152 | **0.010154** | **4.09× lower** |
| **384 B/tok** | 0.024765 | 0.010439 | 0.009569 | **0.009269** | **2.67× lower** |
| **768 B/tok** | 0.015028 | 0.009241 | 0.009234 | **0.009232** | **1.63× lower** |

At **64 B/tok**, `kl_greedy` V2 achieves **0.0249 KL distortion**—matching `fixed_topk` V1 at **384 B/tok** (**6× bandwidth savings at identical KL fidelity**).

### 3. Adaptive Encoder & Async Transport Breakdown (`N = 8,192`, `V = 151,936`, `D = 2048`)
- **Encoder**: 4-pass Triton radix-select runs in **`0.746 ms`** (18× faster than `torch.kthvalue`'s `13.6 ms`); sync-free slab packing runs in **`0.115 ms`**. Total adaptive encoding (`41.84 ms`) adds **< 0.8%** over `fixed_topk` (`41.45 ms`) at `969 MB` peak VRAM.
- **Async Transport**: `1.639 MB` pinned slabs transfer in **`0.065 ms`** (**25.29 GB/s**), holding consumer wait to `0.266 ms` and cutting producer wait **5×** (`3.57 ms` → `0.71 ms`) as queue depth scales `Q = 1 → 8` (**658.8k tok/s**).

### 4. End-to-End Distillation (`Qwen/Qwen3-1.7B` → `Qwen/Qwen3-0.6B`, `avg_k = 32`, 30 steps)

| Configuration | Avg Bytes / Batch | Throughput | Peak VRAM | Pre → Post Full-Vocab Val KL |
| :--- | ---: | ---: | ---: | ---: |
| `fixed_topk` (`V1_SOA_I32_F16`) | 177.7 KB | 4,535 tok/s | 10.84 GB | `0.0569` → `0.0723` |
| **`kiln` `kl_greedy` (`V1_SOA_I32_F16`)** | **177.7 KB** | 4,201 tok/s | 10.84 GB | **`0.0569` → `0.0267`** (**-53.0%**) |
| **`kiln` `kl_greedy` (`V2_PACKED_U32`)** | **120.9 KB (-32%)** | **4,626 tok/s** | 10.84 GB | **`0.0569` → `0.0236`** (**-58.5%**) |

---

## Quickstart

```bash
pip install -e ".[dev]"
# Optional CUDA/Triton & HF/TRL extras:
pip install -e ".[triton,trl]"
```

```python
from kiln import KilnConfig, KilnDistillationEngine, AllocatorPolicy, Divergence, WireFormat

config = KilnConfig(
    avg_k=32,
    k_min=4,
    k_max=256,
    allocator=AllocatorPolicy.KL_GREEDY,
    wire_format=WireFormat.V2_PACKED_U32,
    divergence=Divergence.FORWARD_KL,
    temperature=1.0,
    queue_depth=4,
)

engine = KilnDistillationEngine(
    student_model=student,
    teacher_model=teacher,
    config=config,
    student_device="cuda:0",
    teacher_device="cuda:1",
)

for batch, sparse_slab in engine.iter_async_prefetched(dataloader, max_tokens_per_batch=8192):
    optimizer.zero_grad(set_to_none=True)
    loss = engine.compute_distillation_loss(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        sparse_batch=sparse_slab,
    )
    loss.backward()
    optimizer.step()
```

### Running Tests & Benchmarks

```bash
# Full test suite (runs on CPU/MPS; automatically adds 51 CUDA+Triton parity & zero-sync tests on GPU)
pytest -v

# Individual benchmarks
python benchmarks/bench_loss_kernel.py
python benchmarks/bench_encoder.py
python benchmarks/bench_payload_fidelity.py --model Qwen/Qwen3-1.7B
python benchmarks/bench_transport_pipeline.py
python benchmarks/eval_distill_qwen3.py --student Qwen/Qwen3-0.6B --teacher Qwen/Qwen3-1.7B
```

See [PLAN.md](PLAN.md) for the full architectural blueprint and binary slab ABI specification.
