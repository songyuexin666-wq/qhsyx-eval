#!/usr/bin/env bash
set -euo pipefail

repo_root=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
learner_python=${C3_LEARNER_PYTHON:-/home/aslam/anaconda3/envs/c3-dreamer/bin/python}

exec "$learner_python" "$repo_root/baselines/run_yuexin_experiment.py" "${C3_LAUNCH:-run}" \
  --method dreamerv3_graph \
  --phase smoke \
  --suite dev \
  --m1-variant "${C3_M1_VARIANT:-semantic}" \
  --seed "${C3_SEED:-20261208}" \
  --steps "${C3_SMOKE_STEPS:-2000}" \
  --learner-python "$learner_python" \
  --worker-python "${C3_WORKER_PYTHON:-/home/aslam/c3/bin/c3-habitat-python}" \
  --worker-spec "${C3_WORKER_SPEC:-/home/aslam/c3/data/c3-explore-data-v1/runtime/train_spec.json}" \
  --holdout "${C3_DEV_HOLDOUT:-/home/aslam/c3/data/c3-explore-data-v1/runtime/frozen_evaluation}" \
  --output-root "${C3_OUTPUT_ROOT:-/home/aslam/c3/outputs_ijcai2027/yuexin}"
