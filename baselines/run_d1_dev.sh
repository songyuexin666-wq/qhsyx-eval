#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
repo=$PWD
mode=${1:-check}
case "$mode" in plan|check|run|monitor|bounded|recheck|short|check-short|audit|probe|candidate-check|candidate|candidate-report|find-v1) ;; *) echo "Usage: bash $0 plan|check|run|monitor|bounded|recheck|short|check-short|audit|probe|candidate-check|candidate|candidate-report|find-v1"; exit 2;; esac
session=$(bash Coding/start_session.sh "Step D1 Dev $mode")
export C2_ROOT=${C2_ROOT:-/home/aslam/c3/outputs_ijcai2027/yuexin/c2_complete_20261214_224726}
if [[ "$mode" != plan ]]; then
    source "$C2_ROOT/c2_env.sh"
    export DEV_TRAIN_SPEC DEV_EVAL_SPEC DEV_DATA CUPS_ID
fi
set -euo pipefail
cd "$repo"
export PYTHONPATH="$repo/baselines:$repo/graph_scorer/scripts:$repo/graph_scorer:$repo/third_party/dreamerv3:$repo"
PY=${PY:-/home/aslam/anaconda3/envs/c3-dreamer/bin/python}
steps=${D1_STEPS:-10000}
if [[ "$mode" == short || "$mode" == check-short ]]; then steps=2000; fi
tag=${D1_TAG:-first}
if [[ "$steps" == 10000 && "$mode" != recheck ]]; then tag=${D1_TAG:-final}; fi
export D1_SEED=${D1_SEED:-20261208}
[[ "$tag" =~ ^[A-Za-z0-9_-]+$ && "$steps" =~ ^[0-9]+$ && "$D1_SEED" =~ ^[0-9]+$ ]] || exit 2
rev=$(git rev-parse HEAD)
export D1_DIR="$C2_ROOT/d1_${rev:0:8}_s${D1_SEED}_b${steps}/$tag"
if [[ "$mode" == candidate* || "$mode" == find-v1 ]]; then
    [[ "$steps" == 10000 ]] || { echo "D1 验收只接受 10k"; exit 2; }
    entry=baselines/d1_candidate.py
elif [[ "$mode" == audit || "$mode" == probe ]]; then
    [[ "$steps" == 10000 ]] || { echo "固定复评只接受 10k"; exit 2; }
    entry=baselines/d1_fixed.py
else
    entry=baselines/d1_dev.py
fi
args=("$mode" --steps "$steps" --method "${D1_METHOD:-both}")
if [[ "$mode" == plan || "$mode" == monitor ]]; then
    interval=${D1_WATCH_SECONDS:-0}
    [[ "$interval" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "监控间隔须为非负整数"; exit 2; }
    while true; do
        "$PY" -u baselines/d1_dev.py "${args[@]}"
        if [[ "$mode" != monitor || "$interval" == 0 || ! -e "$D1_DIR/work.lock" ]]; then break; fi
        if flock -n "$D1_DIR/work.lock" true; then break; fi
        sleep "$interval"
    done
    printf '\n- D1 %s 完成。\n' "$mode" >> "$session/session.md"
    exit 0
fi
mkdir -p "$D1_DIR"
exec 9>"$D1_DIR/work.lock"
flock -n 9 || { echo "已有同一 D1 任务在运行"; exit 1; }
log=$(mktemp "$D1_DIR/$mode.XXXXXXXX")
printf '\n- D1 %s，版本 %s，日志 %s。\n' "$mode" "$rev" "$log" >> "$session/session.md"
trap 'printf "\n- %s %s。\n" "$mode" "$([[ $? == 0 ]] && echo 完成 || echo 中止)" >> "$session/session.md"' EXIT
echo "D1 $D1_DIR"
git diff --quiet HEAD -- graph_scorer baselines third_party || { echo '实验代码尚未提交'; exit 1; }
"$PY" -u "$entry" "${args[@]}" 2>&1 | tee "$log"
