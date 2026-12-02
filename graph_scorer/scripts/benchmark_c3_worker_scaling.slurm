#!/bin/bash
#SBATCH --job-name=c3_worker_scale
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/diagnostics/worker_scaling_20260914/slurm-%j.out
set -euo pipefail
release=/data/user/leviccdong/c3_dreamer/releases/iclr_2e47298_nondet
run=/data/user/leviccdong/c3_dreamer/runs/iclr_2e47298_resume_100k
out=/data/user/leviccdong/c3_dreamer/diagnostics/worker_scaling_20260914
jaxenv=/data/user/leviccdong/c3_dreamer/envs/official_224802/jax311_cuda12_011347
mkdir -p "$out"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$release/graph_scorer:$release/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$release"
exec "$jaxenv/bin/python" -u "$out/benchmark_c3_worker_scaling.py" \
  --integration "$run/integration.json" \
  --worker-python "$run/habitat_python.sh" \
  --output "$out" --worker-index 0 \
  --counts 1,2 --duration-seconds 180
