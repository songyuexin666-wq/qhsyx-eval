#!/bin/bash
#SBATCH --job-name=c3_combined_update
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
source_root=$base/releases/iclr_0a108c6_multi_replay
diag=$base/diagnostics/crossfloor_training_20260914
jaxenv=$base/envs/official_224802/jax311_cuda12_011347
upstream=$base/envs/official_224802/c3_dreamerv3_upstream_224802
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$source_root/graph_scorer:$source_root/graph_scorer/scripts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$source_root"
exec "$jaxenv/bin/python" -u graph_scorer/scripts/benchmark_c3_learner_update.py \
  --run "$diag/replay_combined_targeted1" \
  --dataset "$diag/training_twofloor_20" \
  --upstream "$upstream" \
  --agent-dir "$source_root/graph_scorer/scripts" \
  --output "$diag/learner_smoke_combined_targeted1" \
  --batch-size 8 --iterations 3 --replay-items 8192 \
  --trace-iteration -1 --nondeterministic --save-agent
