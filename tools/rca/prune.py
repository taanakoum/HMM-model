#!/usr/bin/env python3
"""Retention: delete run data that no longer serves the investigation or the report, keep references and summaries.

Never pruned: active runs; runs of the open iteration; the baseline run; the cache-source run; milestone runs;
the current proxy/full references; calibration anchors (full/seed/replay runs in .rca/calibration.json); runs of a
search that has no result yet.
Pruned (after their iteration closed): everything else, i.e. rejected/inconclusive/superseded attempts, smoke runs,
search candidates that lost, references that were superseded.

For each pruned run the summary stays in .rca/runs/<id>/ (meta, metrics with per-tool tables, timeline, errors) plus
keep/ (harvest status, leakage probe, inner score, diagnostics) and pruned_manifest.json (path, size, sha256 of every
deleted result JSON; size only for weights/logs). The run directory on $WORKDIR is then removed (symlinked caches are
links: their targets are untouched).

  python3 tools/rca/prune.py              # dry run: what would go, how much space
  python3 tools/rca/prune.py --apply
  python3 tools/rca/prune.py --repo       # also list repository hygiene items (tracked __pycache__, big files)
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rca_common as C  # noqa: E402

KEEP_FILES = ("rca_harvest.json", "rca_leakage.json", "artifacts/wp09/score/inner.json",
              "artifacts/wp09/score/diagnostics.md", "artifacts/wp09/score/diagnostics.json")


def protected_runs(led):
    keep = {}
    src = C.load_json(C.rca_dir() / "cache_source.json") or {}
    cal = C.load_json(C.rca_dir() / "calibration.json") or {}
    for rid, why in [(src.get("run_id"), "cache source"), (led["reference"].get("proxy"), "proxy reference"),
                     (led["reference"].get("full"), "full reference"), (cal.get("full_run"), "calibration anchor"),
                     (cal.get("replay"), "calibration replay")]:
        if rid:
            keep[rid] = why
    for r in cal.get("seed_runs") or []:
        keep[r] = "calibration seeds"
    for ms in led["milestones"]:
        keep[ms["run_id"]] = f"milestone {ms['id']}"
    cur = C.current_iteration(led)
    for it in led["iterations"]:
        if it["class"] == "BASELINE":
            for r in it["runs"]:
                keep[r] = "baseline"
        if cur and it["id"] == cur["id"]:
            for r in it["runs"]:
                keep[r] = "open iteration"
    sdir = C.rca_dir() / "search"
    if sdir.exists():
        for f in sdir.glob("*.json"):
            S = C.load_json(f)
            if not S.get("result"):
                for c in S["candidates"]:
                    for r in c["runs"].values():
                        keep[r] = f"search {S['name']} in progress"
    for m in C.active_runs():
        keep[m["run_id"]] = "active"
    return keep


def du(p):
    tot = 0
    for root, _, files in os.walk(p, followlinks=False):
        for f in files:
            fp = os.path.join(root, f)
            if not os.path.islink(fp):
                try:
                    tot += os.path.getsize(fp)
                except OSError:
                    pass
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--repo", action="store_true")
    a = ap.parse_args()
    import ledger as L
    led = L.load()
    keep = protected_runs(led)
    closed = {it["id"] for it in led["iterations"] if it["status"] == "closed"}
    total = 0
    for m in C.all_runs():
        rid, rd = m["run_id"], Path(m["run_dir"])
        if m.get("pruned"):
            continue
        if rid in keep:
            print(f"keep   {rid}: {keep[rid]}")
            continue
        if m.get("iteration") not in closed:
            print(f"keep   {rid}: iteration {m.get('iteration')} not closed")
            continue
        size = du(rd) if rd.exists() else 0
        total += size
        print(f"PRUNE  {rid}: {size / 1e6:.1f} MB ({m.get('mode')}, iteration {m.get('iteration')})")
        if not a.apply:
            continue
        dst = C.run_dir_meta(rid)
        (dst / "keep").mkdir(parents=True, exist_ok=True)
        for f in KEEP_FILES:
            if (rd / f).exists():
                shutil.copy2(rd / f, dst / "keep" / Path(f).name)
        manifest = []
        if rd.exists():
            for root, _, files in os.walk(rd, followlinks=False):
                for f in files:
                    fp = Path(root) / f
                    if fp.is_symlink():
                        continue
                    rel = str(fp.relative_to(rd))
                    rec = dict(path=rel, bytes=fp.stat().st_size)
                    if fp.suffix == ".json" and "artifacts/wp09/fits" in rel:
                        rec["sha256"] = C.sha256_file(fp)
                    manifest.append(rec)
            C.save_json(dst / "pruned_manifest.json", dict(run_dir=str(rd), t=C.now(), files=manifest))
            shutil.rmtree(rd)
        m["pruned"] = dict(t=C.now(), bytes=size, kept=sorted(os.listdir(dst / "keep")))
        C.save_json(dst / "meta.json", m)
        C.append_jsonl(dst / "timeline.jsonl", dict(t=C.now(), event="pruned", bytes=size))
    print(f"{'freed' if a.apply else 'would free'} {total / 1e9:.2f} GB; runs root {C.runs_root()}")
    if a.repo:
        tracked = C.git("ls-files").splitlines()
        pyc = [f for f in tracked if "__pycache__" in f or f.endswith(".pyc")]
        bigf = [f for f in tracked if (C.root() / f).exists() and (C.root() / f).stat().st_size > 5e6]
        print(f"repo hygiene: {len(pyc)} tracked __pycache__/.pyc files; big tracked files: {bigf[:10]}")
        print("  -> propose an INSTRUMENTATION iteration: `git rm -r --cached` them and extend .gitignore "
              "(never delete reviews/, status/, DECISIONS.md, RESULTS.md or the release).")


if __name__ == "__main__":
    main()
