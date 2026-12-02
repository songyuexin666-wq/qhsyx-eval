#!/bin/bash
#SBATCH --job-name=c3_2e4_smoke_1gpu
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/data/user/leviccdong/c3_dreamer/runs/iclr_2e47298_resume_smoke/slurm-%j.out
set -euo pipefail
root=/data/user/leviccdong/c3_dreamer/releases/iclr_2e47298_nondet
out=/data/user/leviccdong/c3_dreamer/runs/iclr_2e47298_resume_smoke
jaxenv=/data/user/leviccdong/c3_dreamer/envs/official_224802/jax311_cuda12_011347
upstream=/data/user/leviccdong/c3_dreamer/envs/official_224802/c3_dreamerv3_upstream_224802
spec=/data/user/leviccdong/c3_dreamer/specs/iclr_65d9a6c_train.json
worker="$out/habitat_python.sh"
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
  --steps 14064 --batch-size 8 --batch-length 32 \
  --imag-length 15 --imag-last 4 \
  --replay-size 100000 --prefill-steps 1024 --train-ratio 8 \
  --min-new-updates 2 --save-every 1000 --worker-timeout 900 \
  --seed 20260909 --envs 1 --worker-threads 1 \
  --worker-gpus 1 --worker-gpu-offset 0 \
  --frozen-holdout /data/user/leviccdong/c3_dreamer/evaluations/iclr_65d9a6c_frozen
