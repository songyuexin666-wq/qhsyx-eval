#!/usr/bin/env bash
# Run against the existing 637f31b inputs, without collecting or rewriting them.
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
repo="$PWD"
mode=${1:-check}
case "$mode" in check|run|audit|bounded) ;; *) echo "Usage: bash $0 check|run|audit|bounded"; exit 2;; esac
session=$(bash Coding/start_session.sh "实验二 学长 BC 对照 $mode")
export C2_ROOT=${C2_ROOT:-/home/aslam/c3/outputs_ijcai2027/yuexin/c2_complete_20261214_224726}
source "$C2_ROOT/c2_env.sh"
set -euo pipefail
cd "$repo"
export DEV_DATA DEV_TRAIN_SPEC DEV_EVAL_SPEC CUPS_ID SEED=20261208
export PYTHONPATH="$repo/baselines:$repo/graph_scorer/scripts:$repo/graph_scorer:$repo/third_party/dreamerv3:$repo"
PY=${PY:-/home/aslam/anaconda3/envs/c3-dreamer/bin/python}
ref="$C2_ROOT/fusion_637f31be/first"
export TRAIN_POOL="$ref/pool.json" DEV_KB_TEACHER="$ref/teacher"
tag=${BC2_TAG:-first}
[[ "$tag" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
rev=$(git rev-parse HEAD)
variant=${BC2_VARIANT:-bc2}
case "$variant" in bc2|guarded) ;; *) echo "BC2_VARIANT must be bc2 or guarded"; exit 2;; esac
dir="$C2_ROOT/${variant}_${rev:0:8}/$tag"
mkdir -p "$dir"
exec 9>"$dir/work.lock"
flock -n 9 || { echo "同一实验正在运行 $dir"; exit 1; }
log="$dir/${mode}_$(date +%Y%m%d_%H%M%S).log"
printf '\n- 实验二版本 %s，工作目录 %s，日志 %s。\n' "$rev" "$dir" "$log" >> "$session/session.md"
trap 'printf "\n- %s %s。\n" "$mode" "$([[ $? == 0 ]] && echo 完成 || echo 中止)" >> "$session/session.md"' EXIT
run_bc2() {
    echo "实验二目录 $dir"
    git diff --quiet HEAD -- graph_scorer baselines third_party || { echo '存在未提交的实验代码'; exit 1; }
    if [[ "$mode" == audit ]]; then
        "$PY" -u baselines/bc2_review.py audit
        return
    fi
    if [[ "$mode" == bounded ]]; then
        local pair="${BC2_PAIR:-$dir/paired.json}"
        [[ -s "$pair" ]] || { echo "缺少配对结果 $pair，请先 run 或指定 BC2_PAIR"; exit 1; }
        local key
        key=$(sha256sum "$pair" | cut -c1-12)
        "$PY" -u baselines/bc2_review.py bounded "$pair" "$dir/risk_$key.json"
        return
    fi
    if [[ -s "$dir/paired.json" && "$mode" == run ]]; then
        echo "已完成，结果见 $dir/paired.json"
        return
    fi
    args=("$mode" --bc2-reference "$ref")
    if [[ "$variant" == guarded ]]; then args+=(--guard-interactions); fi
    if [[ "$mode" == run ]]; then
        args+=(--pair-output "$dir/paired.json")
        if [[ -s "$dir/training.path" ]]; then
            train=$(cat "$dir/training.path")
            if [[ ! -s "$train/result.json" ]]; then
                echo "上次训练没有完整结果，检查 $train。如需从零重跑请指定新的 BC2_TAG。"
                exit 1
            fi
            args+=(--trained-run "$train")
        fi
    fi
    "$PY" -u baselines/c2_ready.py "${args[@]}" | while IFS= read -r line; do
        if [[ "$line" == "Training /"* && ! -s "$dir/training.path" ]]; then
            printf '%s\n' "${line#Training }" > "$dir/training.path"
        fi
        printf '%s\n' "$line"
    done
    if [[ "$mode" == run ]]; then
        test -s "$dir/paired.json"
        echo "实验二训练和配对评估完成 $dir/paired.json"
    fi
}
run_bc2 2>&1 | tee -a "$log"
