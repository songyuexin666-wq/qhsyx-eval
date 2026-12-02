#!/bin/bash
#SBATCH --job-name=c3_rel_train
#SBATCH --partition=emergency_acd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:3
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/runs/iclr_8ec28ed_relative_stage5k/slurm-%j.out
set -euo pipefail
: "${C3_TARGET_STEPS:?set to 2048 or 5000}"
case "$C3_TARGET_STEPS" in 2048|5000) ;; *) echo "invalid C3_TARGET_STEPS" >&2; exit 2;; esac

base=/data/user/leviccdong/c3_dreamer
root="$base/releases/iclr_8ec28ed_relative_elevator"
out="$base/runs/iclr_8ec28ed_relative_stage5k"
jaxenv="$base/envs/official_224802/jax311_cuda12_011347"
upstream="$base/envs/official_224802/c3_dreamerv3_upstream_224802"
spec="$base/specs/iclr_8ec28ed_relative_train.json"
frozen="$base/evaluations/iclr_8ec28ed_relative_frozen"
worker="$out/habitat_python.sh"
mkdir -p "$out"
if [[ "$C3_TARGET_STEPS" == 5000 ]]; then
  cp "$out/result.json" "$out/qualification_2048_result.json"
fi
cat > "$worker" <<'WORKER'
#!/bin/bash
exec /data/apps/glibc/2.35/lib/ld-linux-x86-64.so.2 \
  --library-path /data/user/leviccdong/c3_dreamer/envs/habitat310/lib:/data/apps/glibc/2.35/lib:/usr/lib64:/lib64 \
  /data/user/leviccdong/c3_dreamer/envs/habitat310/bin/python "$@"
WORKER
chmod +x "$worker"
cd "$root"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/graph_scorer:$root/graph_scorer/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet
export XLA_PYTHON_CLIENT_PREALLOCATE=false
exec "$jaxenv/bin/python" -u graph_scorer/scripts/train_c3_dreamerv3_official.py \
  --upstream "$upstream" --worker-python "$worker" --worker-spec "$spec" \
  --logdir "$out" --platform cuda --nondeterministic-gpu --size size12m \
  --steps "$C3_TARGET_STEPS" --batch-size 8 --batch-length 32 \
  --imag-length 15 --imag-last 4 --replay-size 100000 \
  --prefill-steps 1024 --train-ratio 8 --min-new-updates 20 \
  --save-every 1000 --worker-timeout 900 --seed 20260915 \
  --envs 2 --worker-threads 1 --worker-gpus 2 --worker-gpu-offset 1 \
  --frozen-holdout "$frozen"
