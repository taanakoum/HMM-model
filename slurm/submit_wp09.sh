#!/bin/bash
# (Re)submits ONLY the WP09 training array + collection, e.g. after a time limit or a failed fit.
# The first run uses slurm/run_all.sh (extraction, freeze, checks, training, collection).
#   bash slurm/submit_wp09.sh [gpu|cpu] [-- extra sbatch options...]
# Use the SAME mode as the first run: fits trained on CPU and GPU differ numerically, and a refit
# refuses inner fits from another device. Fits finished under the current freeze are skipped.
cd "$(dirname "$0")/.." || exit 2
mode=gpu
if [ "$#" -gt 0 ] && [ "$1" != "--" ]; then mode=$1; shift; fi
[ "${1:-}" = "--" ] && shift
case "$mode" in gpu|cpu) ;; *) echo "mode must be gpu or cpu" >&2; exit 2;; esac
if command -v squeue >/dev/null; then
    queued=$(squeue -u "$USER" -h -o %j) || { echo "squeue failed; not submitting (locks untouched)." >&2; exit 3; }
else
    queued=""
fi
if grep -q '^p14-' <<< "$queued"; then
    echo "p14-* jobs are still queued or running (squeue -u $USER). Wait or scancel them first;" >&2
    echo "otherwise the same fits could run twice." >&2
    exit 3
fi
mkdir -p artifacts/wp09/logs   # a job whose log folder is missing dies without a log
source slurm/env.sh             # outside set -u: Lmod/conda activation scripts use unset variables
set -euo pipefail
python -B -c "from wp09.train import check_freeze; print('freeze ok', check_freeze()[:16])"
# No p14 job is running, so every remaining lock belongs to a killed process: remove them.
find artifacts/wp09/fits -name '*.lock' -print -delete 2>/dev/null || true
name="plan-$mode-$(date +%Y%m%d-%H%M%S).json"
if [ "$mode" = gpu ]; then
    P14_DEVICE=cuda python -B -m wp09.jobs plan --workers 8 --elements 4 --only-missing --name "$name"
else
    python -B -m wp09.jobs plan --workers 4 --per-config --only-missing --name "$name"
fi
n=$(python -B -m wp09.jobs count --name "$name")
if [ "$n" -eq 0 ]; then echo "every fit is complete under the current freeze; nothing to submit"; exit 0; fi
if [ "$mode" = gpu ]; then
    array=$(sbatch --parsable --array="0-$((n - 1))%4" "$@" slurm/wp09_gpu.sbatch "$name")
else
    array=$(sbatch --parsable --array="0-$((n - 1))%30" --cpus-per-task=8 "$@" slurm/wp09.sbatch "$name")
fi
array=${array%%;*}
echo "WP09 $mode array: job $array, $n elements, plan $name"
collect=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterany:"$array" --job-name=p14-wp09-collect \
    slurm/cpu.sbatch bash slurm/collect_wp09.sh)
collect=${collect%%;*}
echo "collection: job $collect    watch: bash slurm/status.sh    cancel: scancel $array $collect"
