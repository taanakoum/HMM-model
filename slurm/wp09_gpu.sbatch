#!/bin/bash
# One element of the WP09 GPU array: one A100, WORKERS fits side by side on it (one process per fit,
# 1 CPU thread each). The model is small and runs event by event, so a single fit leaves an A100
# mostly idle; packing 8 fits per GPU is what keeps it busy. A configuration's refit starts as soon
# as its 4 inner fits finish. Finished fits are skipped, so resubmitting completes the array.
#   bash slurm/run_all.sh gpu (first run) or bash slurm/submit_wp09.sh gpu (resubmission)
#SBATCH --job-name=p14-wp09-gpu
#SBATCH --output=artifacts/wp09/logs/%x-%A_%a.out
#SBATCH --partition=gpua100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE

if [ -z "${SLURM_JOB_ID:-}" ] || [ -z "${SLURM_ARRAY_TASK_ID:-}" ] || [ "$#" -ne 1 ]; then
    echo "Submit with bash slurm/run_all.sh gpu or bash slurm/submit_wp09.sh gpu (sbatch --array)." >&2
    exit 2
fi
cd "$SLURM_SUBMIT_DIR" || exit 2
export P14_THREADS=1
source slurm/env.sh
set -eo pipefail
export P14_DEVICE=cuda
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # deterministic cuBLAS (wp09.train.run_device)
WORKERS=${SLURM_CPUS_PER_TASK:-8}
echo "job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname), ${WORKERS} fits per GPU, started $(date)"
echo "freeze: $(sha256sum configs/wp09-freeze.json | cut -c1-16)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
# Fail fast, naming the node, if its GPU cannot be used (RUL-Fuse lesson: an exclusive-mode GPU still
# held by another process). Resubmit with --exclude=<node>.
if ! python -c "import torch; torch.zeros(1, device='cuda'); print('GPU ok:', torch.cuda.get_device_name(0))"; then
    echo "BAD GPU NODE: $(hostname)" >&2
    exit 3
fi
python -B -m wp09.jobs run --plan "$1" --element "$SLURM_ARRAY_TASK_ID" --workers "$WORKERS"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader || true
echo "finished $(date)"
