#!/usr/bin/env bash
# Dev only. Use the same worker spec, teacher and seed for every matched arm.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?plan | check | run}
arm=${2:?none | sample | hard | soft | filtered | annealed | eval}
case "$mode" in plan|check|run) ;; *) exit 2 ;; esac
py=${LEARNER_PYTHON:-/home/aslam/anaconda3/envs/c3-dreamer/bin/python}
worker=${WORKER_PYTHON:-/home/aslam/c3/bin/c3-habitat-python}
args=(--phase smoke --suite dev --method lift_nsr --learner-python "$py" --worker-python "$worker"
      --worker-spec "${DEV_TRAIN_SPEC:?set DEV_TRAIN_SPEC}" --seed "${SEED:-20261208}" --steps "${STEPS:-2000}")
if [[ "$arm" == eval ]]; then
    args+=(--stage eval --checkpoint "${AGENT:?set AGENT}" --eval-spec "${DEV_EVAL_SPEC:?set DEV_EVAL_SPEC}"
           --holdout "${DEV_DATA:?set DEV_DATA}" --dev-horizon "${H:-0}" --dev-tau 0.5)
else
    args+=(--dev-bc-arm "$arm" --full-config "${C2_CONFIG:-baselines/c2_dev.json}" --dev-decoder-units 128)
    if [[ "$arm" != none ]]; then
        args+=(--teacher "${DEV_KB_TEACHER:?set DEV_KB_TEACHER}" --teacher-pool "${TRAIN_POOL:?set TRAIN_POOL}")
    fi
fi
exec "$py" baselines/run_yuexin_experiment.py "$mode" "${args[@]}"
