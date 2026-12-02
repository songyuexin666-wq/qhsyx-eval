#!/bin/bash
#SBATCH --job-name=c3_return_smoke
#SBATCH --partition=debug
#SBATCH --nodelist=ACD1-63
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/diagnostics/crossfloor_training_20260914/slurm-%j.out
set -euo pipefail
base=/data/user/leviccdong/c3_dreamer
source_root=$base/releases/iclr_f7aceb5_return_trip
diag=$base/diagnostics/crossfloor_training_20260914
jaxenv=$base/envs/official_224802/jax311_cuda12_011347
upstream=$base/envs/official_224802/c3_dreamerv3_upstream_224802
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$source_root/graph_scorer:$source_root/graph_scorer/scripts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
cd "$source_root"
exec "$jaxenv/bin/python" -u graph_scorer/scripts/collect_c3_crossfloor.py \
  --run "$base/evaluations/iclr_cd81ffd_milestones_20260914/step_020000" \
  --worker-spec "$base/specs/iclr_65d9a6c_train.json" \
  --worker-python "$base/runs/iclr_2e47298_resume_100k/habitat_python.sh" \
  --upstream "$upstream" --output "$diag/training_return_smoke2" \
  --target-crossings 3 --max-episodes 2 --max-segments 64 \
  --seed 20260916
