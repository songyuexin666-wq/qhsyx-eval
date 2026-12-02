#!/bin/bash
#SBATCH --job-name=c3_a1_a4_regress
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=00:10:00
set -euo pipefail
root=/data/user/leviccdong/c3_dreamer/diagnostics/a1_a4_fix_20260914
source_root="$root/candidate"
original_root=/data/user/leviccdong/c3_dreamer/releases/iclr_2e47298_nondet
old=/data/user/leviccdong/c3_dreamer/runs/iclr_2e47298_resume_100k
probe="$root/replay_single_fix.py"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$original_root/graph_scorer:$original_root/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
cd "$source_root"
printf -v worker_dir 'worker_%03d' "$WORKER_INDEX"
exec "$old/habitat_python.sh" -u "$probe" \
  --integration "$old/integration.json" \
  --receipt "$old/habitat_workers/$worker_dir/execution_receipts.jsonl" \
  --episode-id "$EPISODE_ID" --episode-index "$EPISODE_INDEX" \
  --worker-index "$WORKER_INDEX" --max-segments "$MAX_SEGMENTS" \
  --candidate-env "$source_root/graph_scorer/scripts/c3_dreamerv3_habitat_env.py" \
  --fix-segment "$FIX_SEGMENT" \
  --output "$root/$OUTPUT_SUFFIX"
