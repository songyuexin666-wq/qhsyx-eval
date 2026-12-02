#!/bin/bash
set -euo pipefail
out=/data/user/leviccdong/c3_dreamer/diagnostics/policy_worker_20260914/profiles
mkdir -p "$out"
exec /data/apps/glibc/2.35/lib/ld-linux-x86-64.so.2 \
  --library-path /data/user/leviccdong/c3_dreamer/envs/habitat310/lib:/data/apps/glibc/2.35/lib:/usr/lib64:/lib64 \
  /data/user/leviccdong/c3_dreamer/envs/habitat310/bin/python -m cProfile \
  -o "$out/worker_${SLURM_JOB_ID:-manual}_$$.prof" "$@"
