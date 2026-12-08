#!/usr/bin/env bash
set -euo pipefail

repo_root=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
learner_python=${C3_LEARNER_PYTHON:-/home/aslam/anaconda3/envs/c3-dreamer/bin/python}
worker_python=${C3_WORKER_PYTHON:-/home/aslam/c3/bin/c3-habitat-python}
data_root=${C3_DATA_ROOT:-/home/aslam/c3/data/c3-explore-data-v1}
output_root=${C3_OUTPUT_ROOT:-/home/aslam/c3/outputs_ijcai2027/yuexin}
worker_spec=${C3_WORKER_SPEC:-$data_root/runtime/train_spec.json}
dev_holdout=${C3_DEV_HOLDOUT:-$data_root/runtime/frozen_evaluation}
seed=${C3_SEED:-20261208}
steps=${C3_SMOKE_STEPS:-2000}

session_dir=$(bash "$repo_root/Coding/start_session.sh" \
  "玥鑫：Semantic Set Actor Dev 2k 第一轮训练烟测")

if [[ $steps -lt 2000 ]]; then
  echo "C3_SMOKE_STEPS must be at least 2000 for the audited warmup/update gate" >&2
  exit 2
fi

for path in "$learner_python" "$worker_python" "$worker_spec"; do
  if [[ ! -f $path ]]; then
    echo "required file missing: $path" >&2
    exit 2
  fi
done
if [[ ! -d $dev_holdout ]]; then
  echo "Dev holdout directory missing: $dev_holdout" >&2
  exit 2
fi

gpu_count=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
if [[ $gpu_count -lt 2 ]]; then
  echo "two GPUs are required for GPU0 learner + GPU1 Habitat workers" >&2
  exit 2
fi
nvidia-smi

available_kb=$(df -Pk / | awk 'NR == 2 {print $4}')
minimum_kb=$((150 * 1024 * 1024))
if [[ $available_kb -lt $minimum_kb ]]; then
  echo "disk safety gate failed: less than 150 GiB available on /" >&2
  exit 2
fi

git_sha=$(git -C "$repo_root" rev-parse --short=7 HEAD)
timestamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
run_id="yuexin_smoke_semanticset_dev_s${seed}_${git_sha}_${timestamp}"
run_dir="$output_root/smoke/$run_id"

if [[ -e $run_dir ]]; then
  echo "refusing to reuse experiment directory: $run_dir" >&2
  exit 2
fi
mkdir -p "$run_dir"

export PYTHONNOUSERSITE=1
export PYTHONPATH="$repo_root/graph_scorer:$repo_root/graph_scorer/scripts"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=${C3_WORKER_THREADS:-1}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

printf 'session_dir=%s\nrun_id=%s\nrun_dir=%s\ngit_sha=%s\n' \
  "$session_dir" "$run_id" "$run_dir" "$git_sha"

"$learner_python" -u \
  "$repo_root/graph_scorer/scripts/train_c3_dreamerv3_official.py" \
  --upstream "$repo_root/third_party/dreamerv3" \
  --worker-python "$worker_python" \
  --worker-spec "$worker_spec" \
  --frozen-holdout "$dev_holdout" \
  --actor-type semantic_set \
  --action-input semantic_action_v2 \
  --candidate-td-scale 0.1 \
  --logdir "$run_dir" \
  --platform cuda \
  --nondeterministic-gpu \
  --size size12m \
  --steps "$steps" \
  --batch-size 8 \
  --batch-length 32 \
  --imag-length 15 \
  --imag-last 4 \
  --replay-size 100000 \
  --prefill-steps 1024 \
  --train-ratio 8 \
  --min-new-updates 20 \
  --save-every 500 \
  --worker-timeout 900 \
  --seed "$seed" \
  --envs 2 \
  --worker-threads "${C3_WORKER_THREADS:-1}" \
  --worker-gpus 1 \
  --worker-gpu-offset 1 \
  2>&1 | tee "$run_dir/console.log"

printf 'completed_run=%s\nresult=%s\n' \
  "$run_id" "$run_dir/result.json"
