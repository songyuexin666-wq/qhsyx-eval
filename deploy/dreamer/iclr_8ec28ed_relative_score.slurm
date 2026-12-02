#!/bin/bash
#SBATCH --job-name=c3_rel_score
#SBATCH --partition=emergency_acd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/runs/iclr_8ec28ed_relative_stage5k/score-%j.out
set -euo pipefail
: "${C3_SCORE_PHASE:?set to qual2048 or stage5000}"
case "$C3_SCORE_PHASE" in qual2048|stage5000) ;; *) echo "invalid C3_SCORE_PHASE" >&2; exit 2;; esac

base=/data/user/leviccdong/c3_dreamer
root="$base/releases/iclr_8ec28ed_relative_elevator"
jaxenv="$base/envs/official_224802/jax311_cuda12_011347"
upstream="$base/envs/official_224802/c3_dreamerv3_upstream_224802"
run="$base/runs/iclr_8ec28ed_relative_stage5k"
frozen="$base/evaluations/iclr_8ec28ed_relative_frozen"
out="$base/evaluations/iclr_8ec28ed_relative_$C3_SCORE_PHASE"
mkdir -p "$out"
cd "$root"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/graph_scorer:$root/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
exec "$jaxenv/bin/python" -u graph_scorer/scripts/evaluate_c3_world_model.py score \
  --upstream "$upstream" --run "$run" --dataset "$frozen" \
  --output "$out" --batch-size 2 --platform cuda --audit-full-episode
