"""Mechanical WP09 entry-gate check (contract sections 9.1, 12, 14, 20 stage J). Reads no targets or scores."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def status(name):
    p = ROOT / "status" / f"{name}.json"
    return json.loads(p.read_bytes()) if p.exists() else None


def readable(path):
    try:
        with open(path, "rb") as f:
            f.read(1)
        return True
    except OSError:
        return False


def main():
    gates = []

    def gate(name, ok, evidence):
        gates.append(dict(gate=name, result="PASS" if ok else "BLOCKED", evidence=evidence))

    for wp in ("WP00", "WP01", "WP02", "WP03", "WP04", "WP05", "WP06"):
        s = status(wp)
        gate(f"{wp} passed", bool(s) and s["status"].startswith("PASSED"), s["status"] if s else "missing")
    w7 = status("WP07")
    w7r = status("WP07-repair")
    gate("WP07 outer score unlock granted by fresh review (§12 'review before test unlock')",
         bool(w7) and w7.get("score_unlock") is True and bool(w7r) and w7r.get("outer_unlock") is True,
         f"WP07 score_unlock={w7 and w7.get('score_unlock')}, WP07-repair outer_unlock={w7r and w7r.get('outer_unlock')}, "
         f"status={w7 and w7['status']}")
    freeze = ROOT / "configs/wp09-freeze.json"
    gate("Frozen final protocol (labels, masks, metrics, seeds [0,1,2], calibration exclusions, budget, A0/A1/A2)",
         freeze.exists(), str(freeze.relative_to(ROOT)) + (" present" if freeze.exists() else " absent"))
    gate("Final shortlist trained at contract ceilings 50/100/50/30, patience 10, seeds [0,1,2]",
         False, "WP07-repair used 1 epoch/phase and seed 0 only (WP07_REPAIR_REPORT.md); no 3-seed full-epoch fits exist")
    gate("Held-query outage suite, clock sensitivity and §19 comparisons evaluated",
         False, "listed as pending in reviews/WP07-repair-review-02.md")
    w8 = status("WP08")
    gate("WP08 resolved (GPU pilot run, or recorded as not justified)", bool(w8),
         w8["status"] if w8 else "status/WP08.json absent")
    release = ROOT / "artifacts/wp01/releases/ac0d595d6273a04d3004056e5a62db24691516a9fdffbdff752efdd562951c40/release.json"
    gate("Locked WP01 release (outer folds and targets) readable", readable(release), str(release.relative_to(ROOT)))
    rev = ROOT / "reviews/WP02X-review-01.md"
    gate("No unresolved major review findings", False,
         "reviews/WP02X-review-01.md: 3 major findings open (scope logging, shuffled control, E3 applicability)"
         if rev.exists() else "review missing")
    blocked = [g for g in gates if g["result"] != "PASS"]
    out = dict(package="WP09", entry_gates=gates, blocked=len(blocked), passed=len(gates) - len(blocked))
    print(json.dumps(out, indent=1))
    return 0 if not blocked else 3


if __name__ == "__main__":
    sys.exit(main())
