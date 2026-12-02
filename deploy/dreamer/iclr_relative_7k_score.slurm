#!/bin/bash
#SBATCH --job-name=c3_rel_7k_score
#SBATCH --partition=emergency_acd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/evaluations/iclr_relative_7k/score-%j.out
set -euo pipefail

base=/data/user/leviccdong/c3_dreamer
root="$base/releases/iclr_bd6cf4b_relative_finetune"
jaxenv="$base/envs/official_224802/jax311_cuda12_011347"
upstream="$base/envs/official_224802/c3_dreamerv3_upstream_224802"
run="$base/diagnostics/relative_crossfloor_20260915/replay_mixed4"
dataset="$base/evaluations/iclr_8ec28ed_relative_frozen"
out="$base/evaluations/iclr_relative_7k/openloop"

test "$(cat "$run/ckpt/latest")" = 20260916T132925F856932
mkdir -p "$out"
test -z "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)"
cd "$root"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/graph_scorer:$root/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false

exec "$jaxenv/bin/python" -u graph_scorer/scripts/evaluate_c3_world_model.py score \
  --upstream "$upstream" --run "$run" --dataset "$dataset" \
  --output "$out" --batch-size 2 --platform cuda --audit-full-episode
