#!/bin/bash
# One element of an RCA proxy/smoke/calibration array (submitted by tools/rca/stage.py; never by hand).
# Mirrors slurm/wp09_gpu.sbatch: same environment, deterministic CUDA, bad-node check, one process per fit.
#   sbatch [resources] --array=0-(E-1) tools/rca/rca_fits.sbatch rca_tasks.json <cuda|cpu> <workers> <E>
#SBATCH --output=artifacts/wp09/logs/%x-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --export=NONE
#SBATCH --propagate=NONE

if [ -z "${SLURM_JOB_ID:-}" ] || [ -z "${SLURM_ARRAY_TASK_ID:-}" ] || [ "$#" -ne 4 ]; then
    echo "submit with python3 tools/rca/stage.py" >&2; exit 2
fi
cd "$SLURM_SUBMIT_DIR" || exit 2
device=$2; workers=$3; elements=$4
if [ "$device" = cuda ]; then export P14_THREADS=1; else export P14_THREADS=2; fi
source slurm/env.sh
set -eo pipefail
export P14_DEVICE=$device
export CUBLAS_WORKSPACE_CONFIG=:4096:8
echo "RCA element ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname) device $device workers $workers started $(date)"
echo "freeze: $(sha256sum configs/wp09-freeze.json | cut -c1-16)"
if [ "$device" = cuda ]; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
    nvidia-smi --query-gpu=name --format=csv,noheader > "artifacts/wp09/logs/gpu-name-${SLURM_ARRAY_TASK_ID}.txt" || true
    if ! python -c "import torch; torch.zeros(1, device='cuda'); print('GPU ok:', torch.cuda.get_device_name(0))"; then
        echo "BAD GPU NODE: $(hostname)" >&2; exit 3
    fi
fi
python -B tools/rca/run_fits.py "$1" --element "$SLURM_ARRAY_TASK_ID" --elements "$elements" --workers "$workers"
[ "$device" = cuda ] && nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader || true
echo "finished $(date)"
