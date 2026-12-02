#!/bin/bash
set -euo pipefail
diag=/data/user/leviccdong/c3_dreamer/diagnostics/habitat_timers_20260914
export PYTHONPATH="$diag:${PYTHONPATH:-}"
exec /data/apps/glibc/2.35/lib/ld-linux-x86-64.so.2 \
  --library-path /data/user/leviccdong/c3_dreamer/envs/habitat310/lib:/data/apps/glibc/2.35/lib:/usr/lib64:/lib64 \
  /data/user/leviccdong/c3_dreamer/envs/habitat310/bin/python "$@"
