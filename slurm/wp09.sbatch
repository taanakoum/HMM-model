#!/bin/bash
# One element of the WP09 array: a balanced pack of configurations (wp09/jobs.py plan).
# Inside the element, WORKERS subprocesses of 2 threads each run the 4 inner fits of a
# configuration in parallel and its refit as soon as they finish. Finished fits are skipped,
# so resubmitting the same array completes it (resume, not restart).
#   bash slurm/run_all.sh (first run) or bash slurm/submit_wp09.sh (resubmission)
#SBATCH --job-name=p14-wp09
#SBATCH --output=artifacts/wp09/logs/%x-%A_%a.out
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=03:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE

if [ -z "${SLURM_JOB_ID:-}" ] || [ -z "${SLURM_ARRAY_TASK_ID:-}" ] || [ "$#" -ne 1 ]; then
    echo "Submit with bash slurm/submit_wp09.sh (sbatch --array)." >&2
    exit 2
fi
cd "$SLURM_SUBMIT_DIR" || exit 2
source slurm/env.sh
set -eo pipefail
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-2} / 2 ))
echo "job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname), ${WORKERS} workers, started $(date)"
echo "freeze: $(sha256sum configs/wp09-freeze.json | cut -c1-16)"
python -B -m wp09.jobs run --plan "$1" --element "$SLURM_ARRAY_TASK_ID" --workers "$WORKERS"
echo "finished $(date)"
