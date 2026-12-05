# Loads the Project 14 environment on Ruche, inside a job or in a terminal:
#   source slurm/env.sh
# Edit CONDA_MODULE / CONDA_ENV once (RUCHE_RUNBOOK.md §5). Lessons from RUL-Model/OmniFuser:
# use module load + source activate (never conda init/activate: they edit ~/.bashrc), and
# --export=NONE jobs start without the module command, so load the system profile first.

CONDA_MODULE="anaconda3/2023.09-0/none-none"  # the module RUL-Fuse used; check: module avail anaconda miniconda
CONDA_ENV="p14"                               # a clone of RUL-Fuse's "rulfuse" env (runbook §5)

if ! type module >/dev/null 2>&1; then
    source /etc/profile
fi
module purge
module load "$CONDA_MODULE"
source activate "$CONDA_ENV"

if [ -z "${WORKDIR:-}" ]; then echo "WORKDIR is not set (Ruche defines it at login)." >&2; return 1 2>/dev/null || exit 1; fi
# Raw data root: our own upload if present, else RUL-Fuse's Nonastreda copy (same publisher files;
# the extraction job verifies every file against the release checksums and stops on any mismatch).
if [ -z "${P14_DATA:-}" ]; then
    if [ -d "$WORKDIR/p14_data/raw/nonastreda" ]; then export P14_DATA="$WORKDIR/p14_data"
    else export P14_DATA="$WORKDIR/rul_data"; fi
fi
export HF_HOME="$WORKDIR/hf_cache"         # shared with RUL-Fuse; encoders downloaded on the LOGIN node
export HF_HUB_CACHE="$HF_HOME/hub"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    export HF_HUB_OFFLINE=1                # compute nodes have no internet: read the cache only
    export TRANSFORMERS_OFFLINE=1
fi
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export PYTHONDONTWRITEBYTECODE=1
# Thread pools larger than the granted cores slow everything down. CPU fits use 2 threads;
# the GPU job sets P14_THREADS=1 (8 fits share one GPU and 8 cores).
export P14_THREADS="${P14_THREADS:-2}"
export OMP_NUM_THREADS="$P14_THREADS"
export MKL_NUM_THREADS="$P14_THREADS"
export OPENBLAS_NUM_THREADS="$P14_THREADS"
