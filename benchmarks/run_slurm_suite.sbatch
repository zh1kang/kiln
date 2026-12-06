#!/bin/bash
#SBATCH --job-name=kiln-bench
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err

set -euo pipefail

export KILN_ROOT="${KILN_ROOT:-$(pwd)}"
export TRITON_DEFAULT_FP_FUSION=1
export PYTHONPATH="${KILN_ROOT}/src:${KILN_ROOT}"

PY="${PYTHON_BIN:-python3}"
TEACHER_MODEL="${TEACHER_MODEL:-Qwen/Qwen3-1.7B}"
STUDENT_MODEL="${STUDENT_MODEL:-Qwen/Qwen3-0.6B}"

mkdir -p "${KILN_ROOT}/results"
cd "${KILN_ROOT}"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

"${PY}" -m pytest -v
"${PY}" benchmarks/bench_loss_kernel.py --out "${KILN_ROOT}/results/loss_kernel.json"
"${PY}" benchmarks/bench_encoder.py --out "${KILN_ROOT}/results/encoder.json"
"${PY}" benchmarks/bench_payload_fidelity.py --model "${TEACHER_MODEL}" --n-tokens 1024 --budgets 64 128 200 384 768 --out "${KILN_ROOT}/results/fidelity_qwen3_1.7b.json"
"${PY}" benchmarks/bench_transport_pipeline.py --out "${KILN_ROOT}/results/transport.json"

for cfg in "fixed_topk soa_i32_f16" "kl_greedy soa_i32_f16" "kl_greedy packed_u32"; do
    set -- $cfg
    alloc=$1
    wf=$2
    "${PY}" benchmarks/eval_distill_qwen3.py \
        --student "${STUDENT_MODEL}" \
        --teacher "${TEACHER_MODEL}" \
        --allocator "${alloc}" \
        --wire-format "${wf}" \
        --avg-k 32 \
        --steps 30 \
        --batch-size 2 \
        --seq-len 512 \
        --out "${KILN_ROOT}/results/distill_${alloc}_${wf}.json"
done
