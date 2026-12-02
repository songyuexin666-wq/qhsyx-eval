#!/bin/bash
#SBATCH --job-name=c3_a4_screened_smoke
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=00:10:00
set -euo pipefail
root=/data/user/leviccdong/c3_dreamer/diagnostics/a1_a4_fix_20260914
candidate="$root/candidate"
run=/data/user/leviccdong/c3_dreamer/runs/iclr_2e47298_resume_100k
export PYTHONNOUSERSITE=1
export PYTHONPATH="$candidate/graph_scorer:$candidate/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
cd "$candidate"
exec "$run/habitat_python.sh" -u "$root/probe_screened_variant.py" \
  --integration "$run/integration.json" \
  --manifest /data/user/leviccdong/c3_dreamer/datasets/training_scenes_50/MANIFEST.json \
  --scene-id "$SCENE_ID" --segments 20 --output "$root/screened_smoke_$SCENE_ID"
