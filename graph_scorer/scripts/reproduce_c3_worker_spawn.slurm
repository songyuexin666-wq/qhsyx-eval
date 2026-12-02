#!/bin/bash
#SBATCH --job-name=c3_spawn_repro
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/diagnostics/worker_throughput_20260914/repro-%j.out
set -euo pipefail
release=/data/user/leviccdong/c3_dreamer/releases/iclr_8e0f2d7
run=/data/user/leviccdong/c3_dreamer/runs/iclr_8e0f2d7_frontier_100k
base=/data/user/leviccdong/c3_dreamer/diagnostics/worker_throughput_20260914
habitat_python="$run/habitat_python.sh"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${SPAWN_ENV_DIR:-$release/graph_scorer/scripts}:$release/graph_scorer:$release/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
cd "$release"
exec "$habitat_python" -u "$base/reproduce_c3_worker_spawn.py" \
  --integration "$run/integration.json" --worker-index 0 --episode-index 550
