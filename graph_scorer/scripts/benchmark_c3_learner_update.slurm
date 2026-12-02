#!/bin/bash
#SBATCH --job-name=c3_learner_prof
#SBATCH --partition=emergency_acd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/diagnostics/learner_profile_20260914/slurm-%j.out
set -euo pipefail
release=/data/user/leviccdong/c3_dreamer/releases/iclr_8e0f2d7
upstream=/data/user/leviccdong/c3_dreamer/envs/official_224802/c3_dreamerv3_upstream_224802
run=/data/user/leviccdong/c3_dreamer/runs/iclr_8e0f2d7_frontier_100k
dataset=/data/user/leviccdong/c3_dreamer/evaluations/iclr_65d9a6c_frozen
base=/data/user/leviccdong/c3_dreamer/diagnostics/learner_profile_20260914
jaxenv=/data/user/leviccdong/c3_dreamer/envs/official_224802/jax311_cuda12_011347
batch=${BENCH_BATCH:-8}
iterations=${BENCH_ITERS:-3}
trace=${BENCH_TRACE:--1}
trace_window=${BENCH_TRACE_WINDOW:-0}
trace_delay=${BENCH_TRACE_DELAY:-5}
dump_hlo=${BENCH_DUMP_HLO:-0}
nondeterministic=${BENCH_NONDETERMINISTIC:-0}
out="$base/batch_${batch}_${SLURM_JOB_ID}"
mkdir -p "$out"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$release/graph_scorer:$release/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$release"
args=(--run "$run" --dataset "$dataset" --upstream "$upstream"
      --output "$out" --batch-size "$batch" --iterations "$iterations"
      --trace-iteration "$trace" --trace-window-seconds "$trace_window"
      --trace-delay-seconds "$trace_delay")
if test "$dump_hlo" = 1; then args+=(--dump-hlo); fi
if test "$nondeterministic" = 1; then args+=(--nondeterministic); fi
if test -n "${BENCH_AGENT_DIR:-}"; then args+=(--agent-dir "$BENCH_AGENT_DIR"); fi
exec "$jaxenv/bin/python" -u "$base/benchmark_c3_learner_update.py" "${args[@]}"
