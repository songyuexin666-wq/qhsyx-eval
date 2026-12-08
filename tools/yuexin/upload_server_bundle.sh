#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "用法: $0 <bundle文件> <user@server>" >&2
  exit 2
}

[[ $# -eq 2 ]] || usage
bundle=$1
remote=$2
repo_root=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
session_dir=$(bash "$repo_root/Coding/start_session.sh" "玥鑫：上传个人服务器实验代码包")

if [[ ! -f $bundle || ! -f $bundle.sha256 ]]; then
  echo "bundle 或校验文件不存在: $bundle" >&2
  exit 2
fi
(
  cd "$(dirname "$bundle")"
  LC_ALL=C shasum -a 256 -c "$(basename "$bundle").sha256"
)

remote_staging=/home/aslam/yuexin/upload
ssh "$remote" "mkdir -p '$remote_staging'"
scp "$bundle" "$bundle.sha256" "$remote:$remote_staging/"

bundle_size=$(wc -c < "$bundle" | tr -d ' ')
bundle_sha=$(LC_ALL=C shasum -a 256 "$bundle" | awk '{print $1}')
{
  echo
  echo "## 上传结果"
  echo
  echo "- 目标：$remote:$remote_staging/"
  echo "- 文件：$(basename "$bundle")"
  echo "- 大小：$bundle_size bytes"
  echo "- SHA-256：$bundle_sha"
  echo "- 待完成：在服务器核验 SHA-256，并克隆到 /home/aslam/yuexin/IJCAI。"
} >> "$session_dir/session.md"

echo "uploaded=$remote:$remote_staging/$(basename "$bundle")"

