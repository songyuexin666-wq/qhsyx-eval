#!/bin/bash
#SBATCH --job-name=c3_rel_replay
#SBATCH --partition=emergency_acd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/diagnostics/relative_crossfloor_20260915/slurm-%j.out
set -euo pipefail
: "${C3_SOURCE_ROOT:?immutable source release required}"

base=/data/user/leviccdong/c3_dreamer
diag="$base/diagnostics/relative_crossfloor_20260915"
jaxenv="$base/envs/official_224802/jax311_cuda12_011347"
upstream="$base/envs/official_224802/c3_dreamerv3_upstream_224802"
mkdir -p "$diag"
cd "$C3_SOURCE_ROOT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$C3_SOURCE_ROOT/graph_scorer:$C3_SOURCE_ROOT/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
exec "$jaxenv/bin/python" -u graph_scorer/scripts/prepare_c3_crossfloor_replay.py \
  --source-run "$base/runs/iclr_8ec28ed_relative_stage5k" \
  --dataset "$diag/data_a" --dataset "$diag/data_b" \
  --worker-spec "$base/specs/iclr_8ec28ed_relative_train.json" \
  --upstream "$upstream" --output "$diag/replay_mixed4" \
  --mode mixed --repeat 4 --min-crossings 100 \
  --min-up-crossings 50 --min-down-crossings 50
