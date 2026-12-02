#!/bin/bash
#SBATCH --job-name=c3_rel_teacher
#SBATCH --partition=emergency_acd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/diagnostics/relative_crossfloor_20260915/slurm-%j.out
set -euo pipefail
: "${C3_SOURCE_ROOT:?immutable source release required}"
: "${C3_DATA_TAG:?independent dataset tag required}"
: "${C3_DATA_SEED:?independent dataset seed required}"
behavior_seed="${C3_BEHAVIOR_SEED:-20260915}"
target_each="${C3_TARGET_EACH:-25}"
max_episodes="${C3_MAX_EPISODES:-20}"
if (( target_each < 1 || max_episodes < 1 )); then
  echo "direction target and episode limit must be positive" >&2
  exit 2
fi

base=/data/user/leviccdong/c3_dreamer
diag="$base/diagnostics/relative_crossfloor_20260915"
jaxenv="$base/envs/official_224802/jax311_cuda12_011347"
upstream="$base/envs/official_224802/c3_dreamerv3_upstream_224802"
run="$base/runs/iclr_8ec28ed_relative_stage5k"
spec="$base/specs/iclr_8ec28ed_relative_train.json"
worker="$run/habitat_python.sh"
mkdir -p "$diag"
cd "$C3_SOURCE_ROOT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$C3_SOURCE_ROOT/graph_scorer:$C3_SOURCE_ROOT/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
exec "$jaxenv/bin/python" -u graph_scorer/scripts/collect_c3_crossfloor.py \
  --run "$run" --worker-spec "$spec" --worker-python "$worker" \
  --upstream "$upstream" --output "$diag/data_$C3_DATA_TAG" \
  --scene-id habitat_three_floor_asset \
  --variant-id habitat_three_floor_asset:team:all_floors_1_2_1_0 \
  --target-crossings "$((2 * target_each))" \
  --target-up-crossings "$target_each" --target-down-crossings "$target_each" \
  --max-episodes "$max_episodes" --max-segments 96 \
  --worker-timeout 900 --seed "$C3_DATA_SEED" \
  --behavior-seed "$behavior_seed"
