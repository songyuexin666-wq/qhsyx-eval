#!/bin/bash
#SBATCH --job-name=c3_rel_ft7k
#SBATCH --partition=emergency_acd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:3
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/diagnostics/relative_crossfloor_20260915/replay_mixed4/slurm-%j.out
set -euo pipefail
: "${C3_SOURCE_ROOT:?immutable source release required}"
target_steps="${C3_TARGET_STEPS:-7000}"
case "$target_steps" in 6000|7000) ;; *) echo "target must be 6000 or 7000" >&2; exit 2;; esac

base=/data/user/leviccdong/c3_dreamer
out="$base/diagnostics/relative_crossfloor_20260915/replay_mixed4"
jaxenv="$base/envs/official_224802/jax311_cuda12_011347"
upstream="$base/envs/official_224802/c3_dreamerv3_upstream_224802"
spec="$base/specs/iclr_8ec28ed_relative_train.json"
frozen="$base/evaluations/iclr_8ec28ed_relative_frozen"
worker="$out/habitat_python.sh"
test -f "$out/fork_origin.json"
cat > "$worker" <<'WORKER'
#!/bin/bash
exec /data/apps/glibc/2.35/lib/ld-linux-x86-64.so.2 \
  --library-path /data/user/leviccdong/c3_dreamer/envs/habitat310/lib:/data/apps/glibc/2.35/lib:/usr/lib64:/lib64 \
  /data/user/leviccdong/c3_dreamer/envs/habitat310/bin/python "$@"
WORKER
chmod +x "$worker"
cd "$C3_SOURCE_ROOT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$C3_SOURCE_ROOT/graph_scorer:$C3_SOURCE_ROOT/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
export XLA_PYTHON_CLIENT_PREALLOCATE=false
exec "$jaxenv/bin/python" -u graph_scorer/scripts/train_c3_dreamerv3_official.py \
  --upstream "$upstream" --worker-python "$worker" --worker-spec "$spec" \
  --logdir "$out" --platform cuda --nondeterministic-gpu --size size12m \
  --steps "$target_steps" --batch-size 8 --batch-length 32 \
  --imag-length 15 --imag-last 4 --replay-size 100000 \
  --prefill-steps 1024 --train-ratio 8 --min-new-updates 20 \
  --save-every 500 --worker-timeout 900 --seed 20260915 \
  --envs 2 --worker-threads 1 --worker-gpus 2 --worker-gpu-offset 1 \
  --frozen-holdout "$frozen"
