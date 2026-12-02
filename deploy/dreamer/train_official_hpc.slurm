#!/bin/bash
#SBATCH --job-name=c3_official_observed
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
set -euo pipefail
: "${C3_OFFICIAL_ROOT:?release directory required}"
: "${C3_OFFICIAL_JAX_ENV:?JAX Python 3.11 environment required}"
: "${C3_OFFICIAL_SPEC:?worker JSON required}"
: "${C3_OFFICIAL_OUTPUT:?run output directory required}"
: "${C3_HABITAT_ENV:?Habitat Python 3.10 environment required}"
cd "$C3_OFFICIAL_ROOT"
C3_OFFICIAL_UPSTREAM="${C3_OFFICIAL_UPSTREAM:-$C3_OFFICIAL_ROOT/third_party/dreamerv3}"
if [[ ! -f "$C3_OFFICIAL_UPSTREAM/dreamerv3/rssm.py" ]]; then
  echo "Pinned DreamerV3 source not found: $C3_OFFICIAL_UPSTREAM" >&2
  exit 1
fi
mkdir -p "$C3_OFFICIAL_OUTPUT"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$C3_OFFICIAL_ROOT/graph_scorer:$C3_OFFICIAL_ROOT/graph_scorer/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export HABITAT_SIM_LOG=quiet
export MAGNUM_LOG=quiet
# The inherited file descriptor survives this exec wrapper. Habitat's packed
# binaries need the isolated glibc loader; JAX does not inherit its library path.
export C3_GLIBC_ROOT="${C3_GLIBC_ROOT:-/data/apps/glibc/2.35}"
export C3_HABITAT_ENV
C3_WORKER_PYTHON="$C3_OFFICIAL_OUTPUT/habitat_python.sh"
cat > "$C3_WORKER_PYTHON" <<'WORKER'
#!/bin/bash
exec "$C3_GLIBC_ROOT/lib/ld-linux-x86-64.so.2" \
  --library-path "$C3_HABITAT_ENV/lib:$C3_GLIBC_ROOT/lib:/usr/lib64:/lib64" \
  "$C3_HABITAT_ENV/bin/python" "$@"
WORKER
chmod +x "$C3_WORKER_PYTHON"
EXTRA_ARGS=()
if [[ -n "${C3_FROZEN_HOLDOUT:-}" ]]; then
  EXTRA_ARGS+=(--frozen-holdout "$C3_FROZEN_HOLDOUT")
fi
exec "$C3_OFFICIAL_JAX_ENV/bin/python" -u graph_scorer/scripts/train_c3_dreamerv3_official.py \
  --upstream "$C3_OFFICIAL_UPSTREAM" --worker-python "$C3_WORKER_PYTHON" \
  --worker-spec "$C3_OFFICIAL_SPEC" --logdir "$C3_OFFICIAL_OUTPUT" \
  --platform "${C3_OFFICIAL_PLATFORM:-cuda}" --size "${C3_OFFICIAL_SIZE:-size12m}" \
  --steps "${C3_OFFICIAL_STEPS:-100000}" --batch-size "${C3_OFFICIAL_BATCH:-8}" \
  --batch-length "${C3_OFFICIAL_LENGTH:-32}" --imag-length "${C3_OFFICIAL_IMAG:-15}" \
  --imag-last "${C3_OFFICIAL_IMAG_LAST:-8}" \
  --prefill-steps "${C3_OFFICIAL_PREFILL:-256}" \
  --train-ratio "${C3_OFFICIAL_TRAIN_RATIO:-64}" \
  --save-every "${C3_OFFICIAL_SAVE_EVERY:-5000}" \
  --envs "${C3_OFFICIAL_ENVS:-4}" --worker-threads "${C3_OFFICIAL_WORKER_THREADS:-1}" \
  --worker-gpus "${C3_OFFICIAL_WORKER_GPUS:-1}" \
  --worker-gpu-offset "${C3_OFFICIAL_WORKER_GPU_OFFSET:-0}" \
  --worker-timeout "${C3_OFFICIAL_WORKER_TIMEOUT:-900}" \
  "${EXTRA_ARGS[@]}"
