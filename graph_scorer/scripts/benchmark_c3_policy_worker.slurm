#!/bin/bash
#SBATCH --job-name=c3_policy_worker
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/diagnostics/policy_worker_20260914/slurm-%j.out
set -euo pipefail
release=/data/user/leviccdong/c3_dreamer/releases/iclr_8e0f2d7
run=/data/user/leviccdong/c3_dreamer/runs/iclr_8e0f2d7_frontier_100k
base=/data/user/leviccdong/c3_dreamer/diagnostics/policy_worker_20260914
action_source=${BENCH_ACTION_SOURCE:-actor}
profile_worker=${BENCH_PROFILE_WORKER:-0}
out="$base/$action_source"
if test "$profile_worker" = 1; then out="$base/${action_source}_profile"; fi
mkdir -p "$out"
upstream=/data/user/leviccdong/c3_dreamer/envs/official_224802/c3_dreamerv3_upstream_224802
jaxenv=/data/user/leviccdong/c3_dreamer/envs/official_224802/jax311_cuda12_011347
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$release/graph_scorer:$release/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$release"
worker_python="$run/habitat_python.sh"
if test "$profile_worker" = 1; then
  worker_python="$base/benchmark_c3_habitat_profile_python.sh"
fi
exec "$jaxenv/bin/python" -u "$base/benchmark_c3_policy_worker.py" \
  --run "$run" --upstream "$upstream" \
  --worker-python "$worker_python" --output "$out" \
  --worker-index 0 --duration-seconds "${BENCH_DURATION:-900}" \
  --action-source "$action_source"
