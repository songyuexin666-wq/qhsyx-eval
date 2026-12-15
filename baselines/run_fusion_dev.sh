#!/usr/bin/env bash
# Dev-only. Input paths come from the existing C2 environment. No Git push.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mode=${1:-all}
case "$mode" in prepare|collect|audit|all) ;; *) echo "Usage: bash $0 prepare|collect|audit|all"; exit 2;; esac
session=$(bash Coding/start_session.sh "交互教师与配对闭环 $mode")
: "${C2_ROOT:?source the C2 environment first}"
: "${TRAIN_POOL:?}" "${DEV_DATA:?}" "${DEV_TRAIN_SPEC:?}" "${DEV_EVAL_SPEC:?}" "${CUPS_ID:?}"
export TRAIN_POOL DEV_DATA DEV_TRAIN_SPEC DEV_EVAL_SPEC CUPS_ID
export SEED=20261208
export PYTHONPATH="$PWD/baselines:$PWD/graph_scorer/scripts:$PWD/graph_scorer:$PWD/third_party/dreamerv3:$PWD"
PY=${PY:-/home/aslam/anaconda3/envs/c3-dreamer/bin/python}
rev=$(git rev-parse HEAD)
tag=${FUSION_TAG:-first}
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
dir="$C2_ROOT/fusion_${rev:0:8}/$tag"
mkdir -p "$dir"
exec 9>"$dir/work.lock"
flock -n 9 || { echo "本轮已有任务运行，查看 $dir"; exit 1; }
log="$dir/${mode}_$(date +%Y%m%d_%H%M%S).log"
printf '\n- 实验目录 %s，日志 %s。\n' "$dir" "$log" >> "$session/session.md"
trap 'printf "\n- %s，状态 %s。\n" "$mode" "$([[ $? == 0 ]] && echo 完成 || echo 中止)" >> "$session/session.md"' EXIT
main() {
    echo "本轮目录 $dir"
    git diff --quiet HEAD -- graph_scorer baselines third_party || { echo "代码和提交不一致"; exit 1; }
    ready() { "$PY" -u baselines/c2_ready.py "$@"; }
    "$PY" - <<'PY'
import os
from pathlib import Path
from c2_ready import check_dev
frozen = check_dev(Path(os.environ['DEV_DATA']),Path(os.environ['DEV_EVAL_SPEC']),os.environ['CUPS_ID'])
if frozen!='deb03f82662f42fb35c195f9e44d83358abcae6d63f24dd891145e236cdf02d9':
    raise SystemExit('冻结 Dev 和上次实验不同，停止')
print('冻结 Dev 已验证',frozen)
PY
    if [[ ! -f "$dir/pool.json" ]]; then
        ready teacher-prepare --output "$dir/pool.json"
    fi
    export TRAIN_POOL="$dir/pool.json" DEV_KB_TEACHER="$dir/teacher"
    if [[ "$mode" == prepare ]]; then cat "$TRAIN_POOL"; exit 0; fi
    if [[ "$mode" == audit ]]; then ready teacher-audit; exit 0; fi
    if [[ -s "$dir/validated.sha256" ]]; then
        sha256sum -c "$dir/validated.sha256"
    fi
    if [[ -d "$DEV_KB_TEACHER" ]]; then
        ready teacher-verify
    else
        ready teacher-collect --rounds 2 --output "$DEV_KB_TEACHER"
    fi
    ready check
    sha256sum "$TRAIN_POOL" "$DEV_KB_TEACHER/manifest.json" "$DEV_TRAIN_SPEC" "$DEV_EVAL_SPEC" > "$dir/validated.sha256"
    if [[ "$mode" == collect ]]; then exit 0; fi
    if [[ -s "$dir/paired.json" ]]; then echo "已有配对结果 $dir/paired.json"; exit 0; fi
    args=(run --pair-output "$dir/paired.json")
    if [[ -f "$dir/train.log" ]]; then
        train=$(awk '/^Training \// {print $2;exit}' "$dir/train.log")
        if [[ -z "$train" || ! -s "$train/result.json" ]]; then
            echo "上次训练尚未完成，请检查 $dir/train.log。未启动重复训练。"
            exit 1
        fi
        args+=(--trained-run "$train")
        dest="$dir/resume_$(date +%Y%m%d_%H%M%S).log"
    else
        dest="$dir/train.log"
    fi
    ready "${args[@]}" | tee "$dest"
    echo "训练和配对评估完成 $dir/paired.json"
}
main 2>&1 | tee -a "$log"
