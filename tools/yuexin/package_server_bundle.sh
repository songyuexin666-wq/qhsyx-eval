#!/usr/bin/env bash
set -euo pipefail

repo_root=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
session_dir=$(bash "$repo_root/Coding/start_session.sh" "玥鑫：打包个人服务器实验代码")
output_dir=${1:-"$(dirname "$repo_root")/server_upload"}
branch=$(git -C "$repo_root" branch --show-current)

if [[ $branch != feat/yuexin-baselines-eval ]]; then
  echo "必须从 feat/yuexin-baselines-eval 打包，当前分支为: $branch" >&2
  exit 2
fi
if ! git -C "$repo_root" diff --quiet || ! git -C "$repo_root" diff --cached --quiet; then
  echo "存在未提交的 tracked 改动；Git bundle 不会包含这些改动，拒绝打包。" >&2
  exit 2
fi

mkdir -p "$output_dir"
timestamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
git_sha=$(git -C "$repo_root" rev-parse --short=12 HEAD)
bundle_name="IJCAI-yuexin-${git_sha}-${timestamp}.bundle"
bundle_path="$output_dir/$bundle_name"

if [[ -e $bundle_path || -e $bundle_path.sha256 ]]; then
  echo "拒绝覆盖已有打包产物: $bundle_path" >&2
  exit 2
fi

git -C "$repo_root" bundle create "$bundle_path" feat/yuexin-baselines-eval main
git -C "$repo_root" bundle verify "$bundle_path"
(
  cd "$output_dir"
  LC_ALL=C shasum -a 256 "$bundle_name" > "$bundle_name.sha256"
)

bundle_size=$(wc -c < "$bundle_path" | tr -d ' ')
bundle_sha=$(LC_ALL=C shasum -a 256 "$bundle_path" | awk '{print $1}')
{
  echo
  echo "## 打包结果"
  echo
  echo "- 分支：$branch"
  echo "- 提交：$git_sha"
  echo "- 产物：$bundle_path"
  echo "- 大小：$bundle_size bytes"
  echo "- SHA-256：$bundle_sha"
  echo "- 验证：git bundle verify 通过。"
  echo "- 待完成：上传到服务器后，在个人目录克隆并运行 server_preflight.sh。"
} >> "$session_dir/session.md"

printf 'bundle=%s\nchecksum=%s\nsha256=%s\n' \
  "$bundle_path" "$bundle_path.sha256" "$bundle_sha"

