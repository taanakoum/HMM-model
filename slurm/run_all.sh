#!/bin/bash
# One command for the whole Ruche run, as a dependency chain (each step starts only if the previous
# one succeeded; collection runs even after failures):
#   1. extract   cpu_med    label-free features (force/Mantis, images/DINOv2, text/Qwen) for the run's
#                           datasets (configs/wp09.json run_datasets) from the raw data and the
#                           login-node-prefetched encoders (offline)
#   1g. gpucheck gpu_test   (gpu mode) CUDA, reproducibility and CPU=GPU forecast checks, in parallel
#   2. prepare   cpu_short  freeze code/protocol/caches, then all tests against them
#   3. train     gpua100 array (gpu mode: one element per GPU, 8 fits per GPU)
#                cpu_med array (cpu mode: one configuration per element, 4 fits per element)
#   4. collect   cpu_short  integrity checks and the results archive
#   5. sensor    gpua100    (gpu mode, when wear readings are configured) LoRA wear sensor + sensor-informed
#                           first passage (IT-004), a separate model on its own GPU job, after prepare
# Usage:  bash slurm/run_all.sh [gpu|cpu] [-- extra sbatch options for the training array]
#   gpu (default): GPUS=4 elements (Ruche allows 4 GPUs per user), 8 fits side by side on each
#   cpu:           one configuration per element, 4 workers x 2 threads, 30 elements at a time
# Never mix devices within one run: fits trained on CPU and GPU differ numerically.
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
    echo "p14-* jobs are already queued or running; wait or scancel them first." >&2
    exit 3
fi
mkdir -p artifacts/wp09/logs
source slurm/env.sh
set -euo pipefail
if [ ! -d "$P14_DATA/raw/nonastreda" ]; then
    echo "Raw Nonastreda data missing under $P14_DATA/raw/nonastreda (RUCHE_RUNBOOK.md §6)." >&2; exit 2
fi
for kind in force image text; do  # cheap existence check; the extract job verifies every checksum
    python -B -c "
import json, os, pathlib, sys
e = json.load(open('configs/encoders.json'))['encoders']['$kind']
d = pathlib.Path(os.environ['HF_HOME'], 'hub', 'models--' + e['repo'].replace('/', '--'), 'snapshots', e['revision'])
missing = [f for f in e['files'] if not (d / f).exists()]
sys.exit('encoder $kind missing ' + str(missing) + ': run python -B -m wp09.prefetch on the login node' if missing else 0)"
done
rm -f configs/wp09-freeze.json   # a new extraction always gets a new freeze
if [ -d artifacts/wp09/fits ]; then  # results of an earlier extraction can never feed this one
    old="artifacts/wp09/fits-before-$(date +%Y%m%d-%H%M%S)"; mv artifacts/wp09/fits "$old"; echo "moved earlier fits to $old"
fi
name="plan-$mode-$(date +%Y%m%d-%H%M%S).json"
if [ "$mode" = gpu ]; then
    P14_DEVICE=cuda python -B -m wp09.jobs plan --workers 8 --elements 4 --name "$name"
else
    python -B -m wp09.jobs plan --workers 4 --per-config --name "$name"
fi
n=$(python -B -m wp09.jobs count --name "$name")

extract=$(sbatch --parsable --job-name=p14-extract --partition=cpu_med --time=02:00:00 \
    --cpus-per-task=2 --mem=32G slurm/cpu.sbatch python -B -m wp09.extract)  # extractors use 2 threads
extract=${extract%%;*}
after="afterok:$extract"
gpucheck=""
if [ "$mode" = gpu ]; then
    gpucheck=$(sbatch --parsable slurm/gpu_check.sbatch); gpucheck=${gpucheck%%;*}
fi
prepare=$(sbatch --parsable --job-name=p14-prepare --dependency="$after" \
    slurm/cpu.sbatch bash -c 'python -B -m wp09.freeze && python -B -m unittest discover -s tests/unit && python -B -m unittest discover -s tests')
prepare=${prepare%%;*}
dep="afterok:$prepare"; [ -n "$gpucheck" ] && dep="$dep:$gpucheck"
if [ "$mode" = gpu ]; then
    array=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="$dep" --array="0-$((n - 1))%4" "$@" slurm/wp09_gpu.sbatch "$name")
else
    array=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="$dep" --array="0-$((n - 1))%30" --cpus-per-task=8 "$@" \
        slurm/wp09.sbatch "$name")
fi
array=${array%%;*}
sensor=""
if [ "$mode" = gpu ] && python -B -c "import json,sys; sys.exit(0 if json.load(open('configs/wp09.json')).get('wear_auxiliary',{}).get('readings') else 1)"; then
    # IT-004: the LoRA wear sensor is a separate model on its own GPU job (never mixed with the training fits)
    sensor=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:$prepare" slurm/wear_sensor.sbatch)
    sensor=${sensor%%;*}
fi
collect=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterany:"$array" --job-name=p14-wp09-collect \
    slurm/cpu.sbatch bash slurm/collect_wp09.sh)
collect=${collect%%;*}
cat <<EOF
submitted ($mode mode, plan $name, $n training elements):
  1  extract   $extract
  1g gpucheck  ${gpucheck:-not used (cpu mode)}
  2  prepare   $prepare   (after extract succeeds)
  3  train     $array     (after prepare${gpucheck:+ and gpucheck} succeed)
  4  collect   $collect   (after every training element ends)
  5  sensor    ${sensor:-not used}   (LoRA wear sensor, 1 GPU, after prepare succeeds)
watch: bash slurm/status.sh      cancel all: scancel $extract ${gpucheck} $prepare $array $collect ${sensor}
EOF
