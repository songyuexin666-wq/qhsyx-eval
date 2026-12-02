#!/bin/bash
#SBATCH --job-name=c3_replay_combined
#SBATCH --partition=debug
#SBATCH --nodelist=ACD1-63
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/diagnostics/crossfloor_training_20260914/slurm-%j.out
set -euo pipefail
base=/data/user/leviccdong/c3_dreamer
source_root=$base/releases/iclr_0a108c6_multi_replay
diag=$base/diagnostics/crossfloor_training_20260914
jaxenv=$base/envs/official_224802/jax311_cuda12_011347
upstream=$base/envs/official_224802/c3_dreamerv3_upstream_224802
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$source_root/graph_scorer:$source_root/graph_scorer/scripts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$source_root"
for mode in targeted mixed; do
  repeat=1
  if [ "$mode" = mixed ]; then repeat=4; fi
  "$jaxenv/bin/python" -u graph_scorer/scripts/prepare_c3_crossfloor_replay.py \
    --source-run "$base/evaluations/iclr_cd81ffd_milestones_20260914/step_020000" \
    --dataset "$diag/training_twofloor_20" \
    --dataset "$diag/training_with_return_24" \
    --worker-spec "$base/specs/iclr_65d9a6c_train.json" \
    --upstream "$upstream" --output "$diag/replay_combined_${mode}${repeat}" \
    --mode "$mode" --repeat "$repeat" --min-crossings 44
done
