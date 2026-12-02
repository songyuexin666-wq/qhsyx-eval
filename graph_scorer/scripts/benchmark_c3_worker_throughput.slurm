#!/bin/bash
#SBATCH --job-name=c3_worker_speed
#SBATCH --partition=emergency_acd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/diagnostics/worker_throughput_20260914/slurm-%j.out
set -euo pipefail
release=/data/user/leviccdong/c3_dreamer/releases/iclr_8e0f2d7
run=/data/user/leviccdong/c3_dreamer/runs/iclr_8e0f2d7_frontier_100k
out=/data/user/leviccdong/c3_dreamer/diagnostics/worker_throughput_20260914
jaxenv=/data/user/leviccdong/c3_dreamer/envs/official_224802/jax311_cuda12_011347
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$release/graph_scorer:$release/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
cd "$release"
exec "$jaxenv/bin/python" -u "$out/benchmark_c3_worker_throughput.py" \
  --integration "$run/integration.json" \
  --worker-python "$run/habitat_python.sh" \
  --output "$out" --worker-index 0 --duration-seconds 1800
