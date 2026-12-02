#!/bin/bash
#SBATCH --job-name=c3_rel_closedloop
#SBATCH --partition=emergency_acd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/evaluations/iclr_8ec28ed_relative_closedloop/slurm-%j.out
set -euo pipefail
: "${C3_START_INDEX:?set frozen episode index}"

base=/data/user/leviccdong/c3_dreamer
root="${C3_SOURCE_ROOT:-$base/releases/iclr_8ec28ed_relative_elevator}"
tag="${C3_AUDIT_TAG:-baseline}"
out="$base/evaluations/iclr_8ec28ed_relative_closedloop/${tag}_episode_$C3_START_INDEX"
jaxenv="$base/envs/official_224802/jax311_cuda12_011347"
upstream="$base/envs/official_224802/c3_dreamerv3_upstream_224802"
run="$base/runs/iclr_8ec28ed_relative_stage5k"
dataset="$base/evaluations/iclr_8ec28ed_relative_frozen"
spec="$base/specs/iclr_8ec28ed_relative_frozen.json"
worker="$run/habitat_python.sh"
mkdir -p "$out"
cd "$root"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/graph_scorer:$root/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
exec "$jaxenv/bin/python" -u graph_scorer/scripts/evaluate_c3_policy.py \
  --run "$run" --dataset "$dataset" --worker-spec "$spec" \
  --worker-python "$worker" --upstream "$upstream" --output "$out" \
  --method actor --action-selection greedy --policy-platform cpu \
  --start-index "$C3_START_INDEX" --episodes 1 --max-segments 64 \
  --worker-timeout 900
