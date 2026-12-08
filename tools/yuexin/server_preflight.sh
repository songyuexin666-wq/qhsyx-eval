#!/usr/bin/env bash
set -euo pipefail

repo_root=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
session_dir=$(bash "$repo_root/Coding/start_session.sh" "玥鑫：个人服务器目录与实验前置检查")
expected_root=${YUEXIN_REPO_ROOT:-/home/aslam/yuexin/IJCAI}
output_root=${C3_OUTPUT_ROOT:-/home/aslam/c3/outputs_ijcai2027/yuexin}
learner_python=${C3_LEARNER_PYTHON:-/home/aslam/anaconda3/envs/c3-dreamer/bin/python}
worker_python=${C3_WORKER_PYTHON:-/home/aslam/c3/bin/c3-habitat-python}
data_root=${C3_DATA_ROOT:-/home/aslam/c3/data/c3-explore-data-v1}
worker_spec=${C3_WORKER_SPEC:-$data_root/runtime/train_spec.json}
dev_holdout=${C3_DEV_HOLDOUT:-$data_root/runtime/frozen_evaluation}

if [[ $repo_root != "$expected_root" ]]; then
  echo "当前代码目录不是个人实验目录: $repo_root" >&2
  echo "期望目录: $expected_root" >&2
  exit 2
fi
if [[ $(git -C "$repo_root" branch --show-current) != feat/yuexin-baselines-eval ]]; then
  echo "必须位于 feat/yuexin-baselines-eval 分支。" >&2
  exit 2
fi
if ! git -C "$repo_root" diff --quiet || ! git -C "$repo_root" diff --cached --quiet; then
  echo "存在未提交的 tracked 代码改动，拒绝进入训练准备。" >&2
  exit 2
fi

for path in "$learner_python" "$worker_python" "$worker_spec" "$dev_holdout/manifest.json"; do
  if [[ ! -e $path ]]; then
    echo "缺少服务器依赖: $path" >&2
    exit 2
  fi
done

mkdir -p "$output_root"
available_kb=$(df -Pk / | awk 'NR == 2 {print $4}')
minimum_kb=$((150 * 1024 * 1024))
if [[ $available_kb -lt $minimum_kb ]]; then
  echo "磁盘安全门禁失败：/ 可用空间不足 150 GiB。" >&2
  exit 2
fi
gpu_count=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
if [[ $gpu_count -lt 2 ]]; then
  echo "需要两张 GPU：GPU0 learner + GPU1 Habitat workers。" >&2
  exit 2
fi

git_sha=$(git -C "$repo_root" rev-parse HEAD)
{
  echo
  echo "## 前置检查"
  echo
  echo "- 代码目录：$repo_root"
  echo "- 分支：feat/yuexin-baselines-eval"
  echo "- 提交：$git_sha"
  echo "- 输出目录：$output_root"
  echo "- GPU：$gpu_count 张；预定 GPU0 learner、GPU1 workers。"
  echo "- 磁盘：可用空间门禁 >150 GiB，通过。"
  echo "- 依赖：learner、worker、worker spec、Dev holdout 均存在。"
  echo "- 产物：未启动训练，仅完成检查。"
  echo "- 待完成：先运行 plan 审核命令，再显式运行 run。"
} >> "$session_dir/session.md"

nvidia-smi
"$learner_python" "$repo_root/baselines/run_yuexin_experiment.py" list
echo "preflight=passed"

