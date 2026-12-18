#!/usr/bin/env bash
# Keep the checkpoint's original policy, even if the user's branch has moved on.
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
src=$PWD
session=$(bash Coding/start_session.sh 'Dev H3 仅复评电梯执行器')
rev=41f1eb41f7f43f0f81f4c48aeb54f0cd6d6a1733
git cat-file -e "$rev^{commit}" || { echo "请先完整拉取评估版本 $rev"; exit 1; }
export C2_ROOT=${C2_ROOT:-/home/aslam/c3/outputs_ijcai2027/yuexin/c2_complete_20261214_224726}
source "$C2_ROOT/c2_env.sh"
set -euo pipefail
export DEV_TRAIN_SPEC DEV_EVAL_SPEC DEV_DATA
PY=${PY:-/home/aslam/anaconda3/envs/c3-dreamer/bin/python}
work=$(mktemp -d "$C2_ROOT/elevator_fixed_h3.XXXXXXXX")
printf '\n- 固定版本 %s，评估工作目录 %s。\n' "$rev" "$work" >> "$session/session.md"
trap 'printf "\n- 复评%s。\n" "$([[ $? == 0 ]] && echo 完成 || echo 中止)" >> "$session/session.md"' EXIT
git clone --quiet --local --no-checkout "$src" "$work/repo"
cd "$work/repo"
git checkout --quiet --detach "$rev"
test "$(git rev-parse HEAD)" = "$rev"
export PYTHONPATH="$PWD/baselines:$PWD/graph_scorer/scripts:$PWD/graph_scorer:$PWD/third_party/dreamerv3:$PWD"
echo "H3 固定权重复评日志 $work/eval.log"
"$PY" -u baselines/elevator_fixed.py 2>&1 | tee "$work/eval.log"
