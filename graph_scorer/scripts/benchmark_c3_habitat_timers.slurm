#!/bin/bash
#SBATCH --job-name=c3_habitat_timers
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/diagnostics/habitat_timers_20260914/slurm-%j.out
set -euo pipefail
release=/data/user/leviccdong/c3_dreamer/releases/iclr_2e47298_nondet
out=/data/user/leviccdong/c3_dreamer/diagnostics/habitat_timers_20260914
upstream=/data/user/leviccdong/c3_dreamer/envs/official_224802/c3_dreamerv3_upstream_224802
jaxenv=/data/user/leviccdong/c3_dreamer/envs/official_224802/jax311_cuda12_011347
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$release/graph_scorer:$release/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$release"
exec "$jaxenv/bin/python" -u "$out/benchmark_c3_policy_worker.py" \
  --run "$out/run" --upstream "$upstream" \
  --worker-python "$out/benchmark_c3_habitat_timers_python.sh" \
  --output "$out/actor" --worker-index 0 \
  --duration-seconds 600 --action-source actor
