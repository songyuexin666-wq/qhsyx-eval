#!/usr/bin/env bash
set -euo pipefail
# Usage: prepare_official.sh /external/environment [cpu|cuda]
C3_OFFICIAL_ENV=${1:?environment directory required}
C3_OFFICIAL_PLATFORM=${2:-cpu}
C3_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
C3_REPO_ROOT=$(cd -- "$C3_SCRIPT_DIR/../.." && pwd)
C3_OFFICIAL_SOURCE="$C3_REPO_ROOT/third_party/dreamerv3"
if [[ -e "$C3_OFFICIAL_ENV" ]]; then
  echo 'Use a new environment directory.' >&2
  exit 1
fi
[[ "$C3_OFFICIAL_PLATFORM" == cpu || "$C3_OFFICIAL_PLATFORM" == cuda ]]
[[ -f "$C3_OFFICIAL_SOURCE/dreamerv3/rssm.py" ]]
uv venv --python 3.11 "$C3_OFFICIAL_ENV"
PYTHONPATH="$C3_REPO_ROOT/graph_scorer/scripts" "$C3_OFFICIAL_ENV/bin/python" -c \
  "from train_c3_dreamerv3_official import verify_upstream; verify_upstream('$C3_OFFICIAL_SOURCE')"
if [[ "$C3_OFFICIAL_PLATFORM" == cuda ]]; then
  uv pip install --python "$C3_OFFICIAL_ENV/bin/python" -r "$C3_SCRIPT_DIR/official_cuda12.lock"
else
  uv pip install --python "$C3_OFFICIAL_ENV/bin/python" -r "$C3_SCRIPT_DIR/official_cpu.lock"
fi
