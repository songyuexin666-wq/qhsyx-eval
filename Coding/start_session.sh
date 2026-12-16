#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "用法: $0 <工作说明>" >&2
  exit 2
}

[[ $# -eq 1 && -n "$1" ]] || usage

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(git -C "$script_dir" rev-parse --show-toplevel)
# The D1 wrapper and its first child can start within the same second.
# Reserve the directory atomically, retrying only timestamp collisions.
while true; do
  timestamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
  session_dir="$script_dir/$timestamp"
  if mkdir "$session_dir" 2>/dev/null; then break; fi
  [[ -d "$session_dir" ]] || { echo "无法创建会话目录 $session_dir" >&2; exit 1; }
  sleep 1
done
base_commit=$(git -C "$repo_root" rev-parse HEAD)
branch=$(git -C "$repo_root" branch --show-current)
started_at=$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M:%S %Z')

cat > "$session_dir/session.md" <<EOF
# Coding 会话 $timestamp

- 开始时间：$started_at
- 工作说明：$1
- 仓库：$repo_root
- 分支：$branch
- 基线提交：$base_commit

## 结果

进行中。
EOF

printf '%s\n' "$session_dir"
