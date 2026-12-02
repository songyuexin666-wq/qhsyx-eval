#!/bin/bash
#SBATCH --job-name=c3_rel_7k_closed
#SBATCH --partition=emergency_acd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --array=0-9%2
#SBATCH --output=/data/user/leviccdong/c3_dreamer/evaluations/iclr_relative_7k/slurm-%A_%a.out
set -euo pipefail

base=/data/user/leviccdong/c3_dreamer
root="$base/releases/iclr_bd6cf4b_relative_finetune"
jaxenv="$base/envs/official_224802/jax311_cuda12_011347"
upstream="$base/envs/official_224802/c3_dreamerv3_upstream_224802"
run="$base/diagnostics/relative_crossfloor_20260915/replay_mixed4"
dataset="$base/evaluations/iclr_8ec28ed_relative_frozen"
spec="$base/specs/iclr_8ec28ed_relative_frozen.json"
worker="$run/habitat_python.sh"
index="${SLURM_ARRAY_TASK_ID:?array task index required}"
out="$base/evaluations/iclr_relative_7k/closedloop/episode_$index"

test "$(cat "$run/ckpt/latest")" = 20260916T132925F856932
mkdir -p "$out"
test -z "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)"
cd "$root"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/graph_scorer:$root/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet

exec "$jaxenv/bin/python" -u graph_scorer/scripts/evaluate_c3_policy.py \
  --run "$run" --dataset "$dataset" --worker-spec "$spec" \
  --worker-python "$worker" --upstream "$upstream" --output "$out" \
  --method actor --action-selection greedy --policy-platform cpu \
  --start-index "$index" --episodes 1 --max-segments 64 \
  --worker-timeout 900
