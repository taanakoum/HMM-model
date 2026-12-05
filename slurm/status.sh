#!/bin/bash
# One-screen overview (read-only; fine on the login node): jobs, fit progress, failed fits, log errors.
cd "$(dirname "$0")/.." || exit 1
echo "== Your jobs"
command -v squeue >/dev/null && squeue -u "$USER" -o "%.12i %.18j %.2t %.10M %.10l %R" || echo "  (no squeue here)"
echo
echo "== Fits"
"${PYTHON:-python3}" -B -m wp09.jobs status 2>/dev/null || echo "  (activate the environment: source slurm/env.sh)"
echo
echo "== Failed fits (logs in artifacts/wp09/jobs/logs)"
grep -h "^FAILED" artifacts/wp09/logs/*.out 2>/dev/null | sort -u | tail -n 20 || true
echo
echo "== Logs with errors"
for log in artifacts/wp09/logs/*.out; do
    [ -f "$log" ] || continue
    if grep -qE "Traceback|Error|oom-kill|CANCELLED" "$log"; then echo "  $log: $(grep -E "Traceback|Error|oom-kill|CANCELLED" "$log" | tail -n 1 | cut -c1-100)"; fi
    if grep -q "DUE TO TIME LIMIT" "$log"; then echo "  $log: time limit (resubmit: finished fits are skipped)"; fi
done
