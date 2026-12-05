#!/bin/bash
# Harvest step of an RCA run (runs in a cpu_short job after the training array, via slurm/cpu.sbatch,
# inside the p14 environment). Never fails silently: every step's status lands in rca_harvest.json.
#   bash tools/rca/harvest_job.sh <proxy|smoke|replay|calib-seeds|full>
mode=${1:-proxy}
status=()
step() { local name=$1; shift; echo "== $name: $*"; if "$@"; then status+=("\"$name\":0"); else status+=("\"$name\":$?"); fi; }

if [ "$mode" = full ]; then
    # integrity checks + results archive + diagnostics (slurm/collect_wp09.sh runs wp09.diagnose)
    step collect bash slurm/collect_wp09.sh
    step score_inner python -B -m wp09.score --scope inner
    step score_test python -B -m wp09.score --scope test --allow-incomplete
    step recompute python -B -m wp09.recompute
    step test_metrics python -B tools/rca/metrics.py --run-dir . --test --out rca_test_metrics.json
else
    step diagnose python -B -m wp09.diagnose
    step score_inner python -B -m wp09.score --scope inner
fi
step leakage_probe python -B tools/rca/leakage_probe.py --run-dir . --max-fits 4
step metrics python -B tools/rca/metrics.py --run-dir . --out rca_metrics.json --crosscheck
fits_ok=$(grep -h "^ok " artifacts/wp09/logs/*.out 2>/dev/null | wc -l)
fits_failed=$(grep -h "^FAILED " artifacts/wp09/logs/*.out 2>/dev/null | sort -u | wc -l)
IFS=,; echo "{\"mode\":\"$mode\",\"finished\":\"$(date -Iseconds)\",\"fits_ok_lines\":$fits_ok,\"fits_failed\":$fits_failed,\"steps\":{${status[*]}}}" > rca_harvest.json
cat rca_harvest.json
