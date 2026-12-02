#!/usr/bin/env bash
set -euo pipefail

worker_name=${C3_HABITAT_ENV_NAME:-c3-habitat}
if [[ -n "${C3_CONDA_COMMAND:-}" ]]; then
  conda_cmd=$C3_CONDA_COMMAND
elif command -v mamba >/dev/null 2>&1; then
  conda_cmd=mamba
elif command -v conda >/dev/null 2>&1; then
  conda_cmd=conda
elif command -v micromamba >/dev/null 2>&1; then
  conda_cmd=micromamba
else
  echo 'Cannot find Conda, Mamba, or Micromamba.' >&2
  exit 2
fi

if [[ $(basename -- "$conda_cmd") == micromamba ]]; then
  exec "$conda_cmd" run -n "$worker_name" python "$@"
else
  exec "$conda_cmd" run --no-capture-output -n "$worker_name" python "$@"
fi
