#!/bin/bash
# Runs one command on a Ruche CPU node (checks, pilot, freeze verification, packing results).
#   sbatch --job-name=NAME [--partition=cpu_med --time=02:00:00] slurm/cpu.sbatch COMMAND [ARGS...]
# cpu_short allows 1 h and one job at a time; sinfo -s lists the live partitions and limits.
#SBATCH --job-name=p14-cpu
#SBATCH --output=artifacts/wp09/logs/%x-%j.out
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
# Memory per job, not per CPU (4 CPUs x 4G as before): callers override it with --mem (the extract job asks
# for --mem=32G), and sbatch refuses a --mem option next to a --mem-per-cpu directive.
#SBATCH --time=01:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE

if [ -z "${SLURM_JOB_ID:-}" ] || [ "$#" -eq 0 ]; then
    echo "usage: sbatch [options] slurm/cpu.sbatch COMMAND [ARGS...]" >&2
    exit 2
fi
cd "$SLURM_SUBMIT_DIR" || exit 2
source slurm/env.sh
set -eo pipefail
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), partition $SLURM_JOB_PARTITION, started $(date)"
echo "command: $*"
"$@"
echo "finished $(date)"
