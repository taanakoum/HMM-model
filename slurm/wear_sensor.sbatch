#!/bin/bash
# IT-004: the LoRA-fine-tuned DINOv2 flank-wear sensor (a separate model) and its sensor-informed first-passage
# forecast, for the run's datasets, 5 folds x (4 inner + refit). One A100; submitted by slurm/run_all.sh after the
# prepare step (tests) succeeds. Outputs: artifacts/wp09/wear_sensor/ and artifacts/wp09/inspection/sensor/.
#SBATCH --job-name=p14-wear-sensor
#SBATCH --output=artifacts/wp09/logs/%x-%j.out
#SBATCH --partition=gpua100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=06:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "Submit with sbatch (slurm/run_all.sh does it after the prepare step)." >&2
    exit 2
fi
cd "$SLURM_SUBMIT_DIR" || exit 2
source slurm/env.sh
set -eo pipefail
export P14_DEVICE=cuda
echo "wear sensor on $(hostname), started $(date)"
python -B -m wp09.wear_sensor run
python -B -m wp09.inspection summary --mode sensor
echo "finished $(date)"
