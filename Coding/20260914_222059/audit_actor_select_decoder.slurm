#!/bin/bash
#SBATCH --job-name=c3_actor_select_dec
#SBATCH --partition=debug
#SBATCH --nodelist=ACD1-63
#SBATCH --array=0,5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/diagnostics/select_recall_20260914/slurm-%A_%a.out
set -euo pipefail
base=/data/user/leviccdong/c3_dreamer
diag=$base/diagnostics/select_recall_20260914
source_root=$base/releases/iclr_b70ea88_task_order
jaxenv=$base/envs/official_224802/jax311_cuda12_011347
upstream=$base/envs/official_224802/c3_dreamerv3_upstream_224802
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$diag:$source_root/graph_scorer:$source_root/graph_scorer/scripts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
cd "$source_root"
exec "$jaxenv/bin/python" -u "$diag/evaluate_c3_policy.py" \
  --run "$base/evaluations/iclr_cd81ffd_milestones_20260914/step_020000" \
  --dataset "$base/evaluations/iclr_65d9a6c_frozen" \
  --worker-spec "$base/specs/iclr_65d9a6c_frozen.json" \
  --worker-python "$base/runs/iclr_2e47298_resume_100k/habitat_python.sh" \
  --upstream "$upstream" --output "$diag/actor_strict_$SLURM_ARRAY_TASK_ID" \
  --method actor --action-selection greedy --start-index "$SLURM_ARRAY_TASK_ID" \
  --episodes 1 --max-segments 64 --policy-platform cpu
