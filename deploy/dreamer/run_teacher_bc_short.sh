#!/usr/bin/env bash
# Portable teacher-BC continuation run. The target step is cumulative because
# C3 resumes the checkpoint and Replay already present in C3_BC_RUN. Model and
# sampling defaults are read from its saved config so the strict resume check
# cannot be defeated by an accidental shell default. GPU placement stays a
# runtime choice: on two GPUs set C3_WORKER_GPU_OFFSET=1 to reserve GPU 0.
set -euo pipefail

root=${C3_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
: "${C3_WORKER_SPEC:?set C3_WORKER_SPEC to runtime/train_spec.json}"
: "${C3_FROZEN_HOLDOUT:?set C3_FROZEN_HOLDOUT to runtime/frozen_evaluation}"
: "${C3_BC_RUN:?set C3_BC_RUN to the prepared BC checkpoint/Replay directory}"
: "${C3_TARGET_STEPS:?set C3_TARGET_STEPS to the cumulative short-run target}"

learner_python=${C3_LEARNER_PYTHON:-python3}
worker_python=${C3_WORKER_PYTHON:-$root/deploy/dreamer/habitat_python_conda.sh}
upstream=${C3_UPSTREAM:-$root/third_party/dreamerv3}
saved_config=$C3_BC_RUN/config.yaml
[[ -f $saved_config ]] || { echo "missing prepared config: $saved_config" >&2; exit 2; }

# The learner environment already depends on ruamel.yaml. Reading all values in
# one process keeps this launcher independent of system-level YAML utilities.
mapfile -t saved < <("$learner_python" - "$saved_config" <<'PY'
import sys
from ruamel.yaml import YAML

config = YAML(typ='safe').load(open(sys.argv[1]))
fields = (
    (('jax', 'platform'), str),
    (('batch_size',), int),
    (('batch_length',), int),
    (('agent', 'imag_length'), int),
    (('agent', 'imag_last'), int),
    (('replay', 'size'), int),
    (('run', 'train_ratio'), float),
    (('seed',), int),
    (('run', 'envs'), int),
)
for path, convert in fields:
    value = config
    for key in path:
        value = value[key]
    print(convert(value))
print(str(config.get('teacher_sampling_enabled', config.get('agent', {}).get('teacher_bc_scale', 0) > 0)).lower())
PY
)
[[ ${#saved[@]} -eq 10 ]] || { echo "could not read saved training config" >&2; exit 2; }

platform=${C3_PLATFORM:-${saved[0]}}
batch_size=${C3_BATCH_SIZE:-${saved[1]}}
batch_length=${C3_BATCH_LENGTH:-${saved[2]}}
imag_length=${C3_IMAG_LENGTH:-${saved[3]}}
imag_last=${C3_IMAG_LAST:-${saved[4]}}
replay_size=${C3_REPLAY_SIZE:-${saved[5]}}
train_ratio=${C3_TRAIN_RATIO:-${saved[6]}}
seed=${C3_SEED:-${saved[7]}}
envs=${C3_ENVS:-${saved[8]}}

export PYTHONNOUSERSITE=1
export PYTHONPATH="$root/graph_scorer:$root/graph_scorer/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${C3_WORKER_THREADS:-1}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export HABITAT_SIM_LOG=${HABITAT_SIM_LOG:-quiet}
export MAGNUM_LOG=${MAGNUM_LOG:-quiet}

teacher_flags=()
if [[ ${C3_TEACHER_SAMPLING_ENABLED:-${saved[9]}} == true ]]; then
  teacher_flags+=(--teacher-sampling-enabled)
elif [[ ${C3_TEACHER_SAMPLING_ENABLED:-${saved[9]}} == false ]]; then
  teacher_flags+=(--no-teacher-sampling-enabled)
else
  echo "C3_TEACHER_SAMPLING_ENABLED must be true or false" >&2; exit 2
fi
gpu_flags=()
if [[ $platform == cuda && ${C3_NONDETERMINISTIC_GPU:-1} == 1 ]]; then
  gpu_flags+=(--nondeterministic-gpu)
fi

exec "$learner_python" -u "$root/graph_scorer/scripts/train_c3_dreamerv3_official.py" \
  --upstream "$upstream" \
  --worker-python "$worker_python" \
  --worker-spec "$C3_WORKER_SPEC" \
  --frozen-holdout "$C3_FROZEN_HOLDOUT" \
  --logdir "$C3_BC_RUN" \
  --platform "$platform" "${gpu_flags[@]}" \
  --size "${C3_MODEL_SIZE:-size12m}" \
  --steps "$C3_TARGET_STEPS" \
  --batch-size "$batch_size" \
  --batch-length "$batch_length" \
  --imag-length "$imag_length" \
  --imag-last "$imag_last" \
  --replay-size "$replay_size" \
  --prefill-steps "${C3_PREFILL_STEPS:-1024}" \
  --train-ratio "$train_ratio" \
  --min-new-updates "${C3_MIN_NEW_UPDATES:-20}" \
  "${teacher_flags[@]}" \
  --teacher-bc-scale "${C3_TEACHER_BC_SCALE:-0.1}" \
  --min-teacher-rows-per-update "${C3_MIN_TEACHER_ROWS_PER_UPDATE:-1}" \
  --teacher-sample-fraction "${C3_TEACHER_SAMPLE_FRACTION:-0.5}" \
  --save-every "${C3_SAVE_EVERY:-500}" \
  --worker-timeout "${C3_WORKER_TIMEOUT:-900}" \
  --seed "$seed" \
  --envs "$envs" \
  --worker-threads "${C3_WORKER_THREADS:-1}" \
  --worker-gpus "${C3_WORKER_GPUS:-1}" \
  --worker-gpu-offset "${C3_WORKER_GPU_OFFSET:-0}"
