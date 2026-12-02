#!/bin/bash
#SBATCH --job-name=c3_a4_route_replay
#SBATCH --partition=emergency_acd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=00:30:00
set -euo pipefail
release=/data/user/leviccdong/c3_dreamer/releases/iclr_2e47298_nondet
run=/data/user/leviccdong/c3_dreamer/runs/iclr_2e47298_resume_100k
diag=/data/user/leviccdong/c3_dreamer/diagnostics/skill_preconditions_20260914
export PYTHONNOUSERSITE=1
export PYTHONPATH="$release/graph_scorer:$release/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
cd "$release"
episode_id=${EPISODE_ID:-habitat-observed:ed1d8a391781486484acb374fd2e5944}
episode_index=${EPISODE_INDEX:-27}
worker_index=${WORKER_INDEX:-0}
max_segments=${MAX_SEGMENTS:-15}
output_suffix=${OUTPUT_SUFFIX:-exact_replay_pRbA_episode27}
printf -v worker_dir 'worker_%03d' "$worker_index"
exec "$run/habitat_python.sh" -u "$diag/replay_interaction_route.py" \
  --integration "$run/integration.json" \
  --receipt "$run/habitat_workers/$worker_dir/execution_receipts.jsonl" \
  --episode-id "$episode_id" --episode-index "$episode_index" \
  --worker-index "$worker_index" --max-segments "$max_segments" \
  --output "$diag/$output_suffix"
