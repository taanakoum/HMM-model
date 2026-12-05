#!/bin/bash
# GPU check (gpu_test, a few minutes): CUDA works in the p14 environment, a fit is reproducible on the
# GPU, and the same weights forecast the same values on CPU and GPU (tests/unit/test_wp09_e2e.py Gpu).
# Submitted by slurm/run_all.sh gpu in parallel with the extraction; training waits for it.
#SBATCH --job-name=p14-gpucheck
#SBATCH --output=artifacts/wp09/logs/%x-%j.out
#SBATCH --partition=gpu_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE

cd "$SLURM_SUBMIT_DIR" || exit 2
source slurm/env.sh
set -eo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch; x = torch.randn(256, 256, device='cuda'); print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), 'matmul ok', float((x @ x).sum()))"
python -B -m unittest -v tests.unit.test_wp09_e2e.Gpu
echo "finished $(date)"
