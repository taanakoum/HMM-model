#!/bin/bash
# Verifies fit completeness and integrity, then packs results for download. Scoring runs on the laptop
# (wp09.score; in a sealed run only after the reviewer unlock). Exits nonzero on any integrity problem.
set -euo pipefail
python -B -m wp09.jobs status
# Health report first, so it exists even when an integrity check fails below (never fails this job):
# faults, convergence, overfitting, generalization -> artifacts/wp09/score/diagnostics.{md,json}
python -B -m wp09.diagnose || echo "diagnostics failed (see above); integrity checks continue"
# Integrity checks: the archive is written even when they fail (partial results stay downloadable);
# the job's exit status is theirs.
set +e
python -B - <<'EOF'
import json
from pathlib import Path
from wp09.jobs import configs
from wp09.train import P, check_freeze, result_path
freeze = check_freeze()
seal = P.get("seal_test", True)
bad = []
for c in configs():
    for role in ("inner0", "inner1", "inner2", "inner3", "refit"):
        p = result_path(*c, role)
        if p.exists():
            r = json.loads(p.read_bytes())
            if r["freeze_sha256"] != freeze or (role == "refit" and seal) != r["sealed"]:
                bad.append(str(p))
            if r["sealed"] and any("y" in v for vs in r["predictions"].values() for v in vs.values()):
                bad.append(str(p) + " (labels in sealed output)")
            if set(r["label_scope"]) & set(r["query_scope"]) and role == "refit":
                bad.append(str(p) + " (a forecast tool was a training-label tool)")
            if role == "refit" and P.get("ensemble", {}).get("enabled"):
                e = r.get("ensemble") or {}
                fix = f"python -B -m wp09.ensemble {r['dataset']} {r['fold']} {r['architecture']} {r['seed']} --write"
                if "error" in e:
                    bad.append(str(p) + f" (bag failed: {e['error']}; recompute: {fix})")
                elif len(e.get("members", [])) != 5 or any(set(e["predictions"].get(u, {})) != set(v)
                                                           for u, v in r["predictions"].items()):
                    bad.append(str(p) + f" (registered bag of the 5 fits missing or incomplete; recompute: {fix})")
            if r["architecture"] == "A1r" and not r.get("embedding_reference"):
                bad.append(str(p) + " (A1r fit without embedding references)")
from wp09.fewshot import result_path as study_path, tasks
for t in tasks():
    p = study_path(t)
    if p.exists():
        r = json.loads(p.read_bytes())
        if r["freeze_sha256"] != freeze or r["sealed"] != seal or set(r["fit_scope"] + r["monitor_scope"]) & set(r["query_scope"]):
            bad.append(str(p))
        if r["sealed"] and any("y" in v for vs in r["predictions"].values() for v in vs.values()):
            bad.append(str(p) + " (labels in sealed output)")
devices = set()
for p in list(Path("artifacts/wp09/fits").rglob("*.json")):
    devices.add(json.loads(p.read_bytes()).get("device", "cpu").split(":")[0])
if len(devices) > 1:
    bad.append(f"fits from several devices: {sorted(devices)}")
print("devices:", sorted(devices))
print("integrity problems:", bad or "none")
raise SystemExit(1 if bad else 0)
EOF
integrity=$?
# IT-003 / IT-005: the inspection-informed setting (CPU, seconds; reported separately from the label-free model)
# and accuracy by life third (inner out-of-fold). Non-fatal: reporting never masks the integrity result above.
python -B -m wp09.inspection run || echo "inspection-informed setting failed (non-fatal)"
python -B -m wp09.inspection summary > /dev/null || echo "inspection summary failed (non-fatal)"
# IT-007: sensor-informed first passage from the sensors trained inside the A1rw fits
python -B -m wp09.wear_sensor forecasts || echo "sensor forecasts failed (non-fatal)"
python -B -m wp09.inspection summary --mode sensor > /dev/null || echo "sensor summary failed (non-fatal)"
python -B -m wp09.life_thirds || echo "life-third report failed (non-fatal)"
set -e
pilot=""
[ -f artifacts/wp09/pilot.json ] && pilot=artifacts/wp09/pilot.json
# Exclude this job's own still-open log and transient files; no silent fallback archive.
tar -czf artifacts/wp09-results.tar.gz --exclude='p14-wp09-collect-*' --exclude='*.lock' --exclude='*.tmp' \
    artifacts/wp09/fits artifacts/wp09/jobs artifacts/wp09/logs configs/wp09-freeze.json \
    artifacts/wp09-features.json artifacts/wp09-descriptors artifacts/wp09-multimodal artifacts/wp09-mantis \
    $(ls -d artifacts/wp09/score artifacts/wp09/inspection artifacts/wp09/wear_sensor 2>/dev/null) $pilot  # everything the freeze lists, so the laptop can verify it and score
sha256sum artifacts/wp09-results.tar.gz | tee artifacts/wp09-results.tar.gz.sha256
ls -lh artifacts/wp09-results.tar.gz
if [ "$integrity" -ne 0 ]; then
    echo "INTEGRITY PROBLEMS (listed above): the archive holds the results as they are; fix and re-collect"
fi
exit "$integrity"
