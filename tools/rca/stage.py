#!/usr/bin/env python3
"""Stage and submit one RCA run on Ruche from a committed state (run on the LOGIN node, stdlib only).

A run is an immutable snapshot of a commit in <runs_root>/<run_id> (git archive), with the WP09 feature caches
linked read-only from the cache-source run (or re-extracted when extraction code changed), and a SLURM chain:

  [extract cpu_med] -> prepare (freeze [+ plan]) -> train (GPU array) -> harvest (diagnose + rca metrics [+ score])
                       tests (unit + code tests, parallel with train; a run whose tests fail cannot be accepted)
                       [gpucheck gpu_test, full mode]

Modes
  proxy        calibrated inner-only subset (default archs/folds/seeds from .rca/calibration.json or config)
  full         the whole registered protocol exactly as committed (all archs, inner + refits + bag + studies),
               scored inner and test (test readable only inside a milestone). Needs --justify.
  replay       proxy scope on an unchanged commit: harness check (must reproduce the reference fits)
  calib-seeds  A1 inner fits with extra seeds (noise floor for calibration)
  smoke        2 inner fits (fold 0, rotations 0-1): checks a patch runs end to end before spending a proxy

  python3 tools/rca/stage.py --mode proxy [--archs A1,A1r] [--folds 0,1,2] [--seeds 0] [--dry-run]
  python3 tools/rca/stage.py --mode full --justify "milestone after IT-007, IT-009, IT-012"
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rca_common as C  # noqa: E402

CACHES = ("artifacts/wp09-descriptors", "artifacts/wp09-multimodal", "artifacts/wp09-mantis",
          "artifacts/wp09-features.json")
ARCH_FACTOR = {"A0": 0.9, "A1": 1.0, "A1r": 1.15, "A1c": 1.0, "A2": 1.1}


def parse_list(s, cast=str):
    return [cast(x) for x in s.split(",")] if s else None


def proxy_scope(a, mode):
    cfg = C.config()["proxy"]
    cal = C.load_json(C.rca_dir() / "calibration.json") or {}
    scope = dict(dataset=cfg["dataset"], archs=cal.get("archs", cfg["archs"]), folds=cal.get("folds", cfg["folds"]),
                 seeds=cal.get("seeds", cfg["seeds"]), roles=cfg["roles"])
    if mode == "smoke":
        scope.update(folds=[scope["folds"][0]], seeds=[0], roles=["inner0", "inner1"])
    if mode == "calib-seeds":
        scope.update(archs=["A1"], seeds=[1, 2])
    for k, cast in (("archs", str), ("folds", int), ("seeds", int), ("roles", str)):
        v = parse_list(getattr(a, k), cast)
        if v:
            scope[k] = v
    return scope


def fit_minutes():
    cal = C.load_json(C.rca_dir() / "calibration.json") or {}
    return float(cal.get("fit_minutes", 4.0))  # GPU estimate before calibration (RUCHE_RUNBOOK.md: 1-6 min/fit)


def gpu_hours_last_24h():
    tot, cutoff = 0.0, time.time() - 86400
    for m in C.all_runs():
        t = m.get("submitted_epoch", 0)
        if t >= cutoff:
            tot += m.get("gpu_hours") if m.get("gpu_hours") is not None else m.get("est_gpu_hours", 0.0)
    return tot


def cache_source():
    return C.load_json(C.rca_dir() / "cache_source.json")


def needs_extraction(commit):
    src = cache_source()
    if not src:
        return True, "no cache-source run yet (the baseline extracts)"
    globs = C.config()["paths"]["extraction_sensitive_globs"]
    changed = [f for f in C.git("diff", "--name-only", src["commit"], commit).splitlines() if C.match_any(f, globs)]
    return (bool(changed), f"extraction-sensitive files changed since {src['commit'][:10]}: {changed}" if changed
            else f"caches linked from {src['run_dir']}")


def snapshot(commit, run_dir):
    run_dir.mkdir(parents=True, exist_ok=False)
    C.sh(f"git archive --format=tar {commit} | tar -x -C {C.quote(run_dir)}", cwd=C.root())
    for d in ("artifacts/wp09/logs", "artifacts/wp09/jobs/logs"):
        (run_dir / d).mkdir(parents=True, exist_ok=True)
    fz = run_dir / "configs/wp09-freeze.json"
    if fz.exists():
        fz.unlink()  # a new freeze is always made on Ruche for this snapshot


def overlay_protocol(run_dir, scope):
    """Proxy-only overlay: run_datasets and seeds (wp09.train only accepts seeds listed in the protocol).
    Recorded in meta; FULL runs never get an overlay."""
    p = run_dir / "configs/wp09.json"
    proto = json.loads(p.read_text(encoding="utf8"))
    before = dict(seeds=proto.get("seeds"), run_datasets=proto.get("run_datasets"))
    proto["seeds"] = sorted(set(scope["seeds"]))
    proto["run_datasets"] = [scope["dataset"]]
    p.write_text(json.dumps(proto, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    return dict(before=before, after=dict(seeds=proto["seeds"], run_datasets=proto["run_datasets"]))


def link_caches(run_dir):
    src = Path(cache_source()["run_dir"])
    linked = []
    for c in CACHES:
        s = src / c
        if s.exists():
            dst = run_dir / c
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(s, dst)
            linked.append(c)
    return linked


def tasks_for(scope):
    return [[scope["dataset"], k, a, s, r] for a in scope["archs"] for k in scope["folds"] for s in scope["seeds"]
            for r in scope["roles"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=("proxy", "full", "replay", "calib-seeds", "smoke"))
    ap.add_argument("--archs")
    ap.add_argument("--folds")
    ap.add_argument("--seeds")
    ap.add_argument("--roles")
    ap.add_argument("--device", choices=("cuda", "cpu"))
    ap.add_argument("--justify", default="")
    ap.add_argument("--overlay", help='JSON of dotted configs/wp09.json keys from rca_search_space.json, e.g. '
                    '\'{"learning_rates.hmm": 0.003}\' (AutoML candidates; proxy/smoke/replay only)')
    ap.add_argument("--tag", default="", help="free label, e.g. search name and candidate (S1:c3)")
    ap.add_argument("--no-tests", action="store_true", help="skip the test job: only for commits whose full test "
                    "suite already passed in an earlier run (overlay-only search candidates)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = C.config()
    rc = cfg["ruche"]
    led = C.ledger()
    if not led:
        raise SystemExit("ledger missing: python3 tools/rca/ledger.py init")
    it = C.current_iteration(led)
    if not it:
        raise SystemExit("REFUSED: no open iteration. Every run belongs to an iteration (ledger.py open).")
    if led["loop"]["status"] != "running":
        raise SystemExit(f"REFUSED: loop is {led['loop']['status']}")
    dirty = C.dirty_guarded()
    if dirty:
        raise SystemExit(f"REFUSED: commit first ({dirty[:6]}): a run must map to exactly one commit.")
    commit = C.head_commit()
    import subprocess
    if subprocess.run([sys.executable, str(Path(__file__).parent / "codemap.py"), "--check"], cwd=C.root(),
                      capture_output=True).returncode != 0:
        raise SystemExit("REFUSED: CODEMAP.md is stale: `python3 tools/rca/codemap.py --write`, annotate changed modules "
                         "in notes/codemap_notes.md, commit, then stage.")
    behavioural = it["class"] not in ("BASELINE", "CALIBRATION_RUN", "INSTRUMENTATION")
    overlay_kv = json.loads(a.overlay) if a.overlay else {}
    if overlay_kv:
        if a.mode == "full":
            raise SystemExit("REFUSED: overlays are for proxy/smoke/replay; commit the chosen values for a full run.")
        space = C.load_json(C.root() / "rca_search_space.json", {}).get("params", {})
        bad = [k for k in overlay_kv if k not in space]
        if bad:
            raise SystemExit(f"REFUSED: overlay keys {bad} are not in rca_search_space.json (the human-approved space).")
    if a.no_tests and commit not in (C.load_json(C.rca_dir() / "tests_ok.json", {}) or {}):
        raise SystemExit("REFUSED: --no-tests only for a commit whose full test suite already passed in an RCA run.")
    if a.mode in ("proxy", "smoke") and behavioural and commit == it["commit_open"] and not overlay_kv:
        raise SystemExit("REFUSED: nothing committed since the iteration opened; commit the change first "
                         "(message 'IT-xxx: ...').")
    if a.mode == "full" and cfg["budget"]["full_runs_need_justification"] and not a.justify:
        raise SystemExit("REFUSED: full runs need --justify (milestone reason).")
    for m in C.active_runs():
        if m.get("iteration") == it["id"] and m.get("commit") == commit and m.get("mode") == a.mode:
            raise SystemExit(f"REFUSED: {m['run_id']} already runs this commit in mode {a.mode}; monitor it.")

    device = a.device or rc["proxy_device"]
    workers = rc["workers_per_gpu"] if device == "cuda" else 4
    ts = time.strftime("%m%d-%H%M%S")
    run_id = f"{it['id']}-{a.mode}-{commit[:7]}-{ts}"
    run_dir = C.runs_root() / run_id
    extract, why = needs_extraction(commit)

    if a.mode == "full":
        scope = dict(dataset="as registered", archs="all registered", folds="all", seeds="as registered",
                     roles="inner+refit+bag+studies")
        n_fits = 115
        elements = 4
        est = round(n_fits * fit_minutes() * 1.4 / 60 / workers * 1.3 * 4 / 4, 2)
        part, tlimit = rc["full_partition"], rc["full_time"]
    else:
        scope = proxy_scope(a, a.mode)
        tasks = tasks_for(scope)
        n_fits = len(tasks)
        lanes = workers
        elements = max(1, min(rc["max_gpus_per_proxy"], math.ceil(n_fits / (2 * lanes))))
        waves = math.ceil(n_fits / (elements * lanes))
        wall_min = waves * fit_minutes() * 1.3
        est = round(elements * wall_min / 60, 2) if device == "cuda" else 0.0
        part = rc["proxy_partition"] if device == "cuda" else "cpu_med"
        tlimit = (C.load_json(C.rca_dir() / "calibration.json") or {}).get("proxy_time_limit", rc["proxy_time"])
        if a.mode == "smoke":
            tlimit = "00:30:00"
    budget = cfg["budget"]
    if device == "cuda":
        if a.mode != "full" and est > budget["gpu_hours_per_proxy"] and not a.justify:
            raise SystemExit(f"REFUSED: estimated {est} GPU-h > per-proxy cap {budget['gpu_hours_per_proxy']}; shrink the "
                             "scope or pass --justify.")
        used = gpu_hours_last_24h()
        if used + est > budget["gpu_hours_per_day"]:
            raise SystemExit(f"REFUSED: 24 h GPU budget: used/committed {used:.2f} + {est} > {budget['gpu_hours_per_day']}. "
                             "Wait, or ask the user to raise budget.gpu_hours_per_day.")

    plan = dict(run_id=run_id, iteration=it["id"], mode=a.mode, commit=commit, run_dir=str(run_dir), scope=scope,
                device=device, partition=part, time_limit=tlimit, n_fits=n_fits, elements=elements,
                workers=workers, est_gpu_hours=est, caches=("extract" if extract else "linked"), cache_note=why,
                justify=a.justify)
    if a.dry_run:
        print(json.dumps(plan, indent=1))
        print("dry run: nothing created or submitted")
        return
    if not C.have_slurm():
        raise SystemExit("sbatch not found: stage.py must run on a Ruche login node")

    snapshot(commit, run_dir)
    overlay = None if a.mode == "full" else overlay_protocol(run_dir, scope)
    if overlay_kv:
        pp = run_dir / "configs/wp09.json"
        proto = json.loads(pp.read_text(encoding="utf8"))
        for k, v in overlay_kv.items():
            d = proto
            *head, last = k.split(".")
            for h in head:
                d = d[h]
            if last not in d:
                raise SystemExit(f"overlay key {k} does not exist in configs/wp09.json")
            d[last] = v
        pp.write_text(json.dumps(proto, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
        overlay["search"] = overlay_kv
    linked = [] if extract else link_caches(run_dir)
    prefix = rc["job_prefix"] + it["id"].lower()
    acct = [f"--account={rc['account']}"] if rc.get("account") else []
    jobs = {}
    dep = []
    if extract:
        jobs["extract"] = C.sbatch([*acct, f"--job-name={prefix}-extract", "--partition=cpu_med",
                                    f"--time={rc['extract_time']}", "--cpus-per-task=2", "--mem=32G",
                                    "slurm/cpu.sbatch", "python", "-B", "-m", "wp09.extract"], cwd=run_dir)
        dep = [f"--dependency=afterok:{jobs['extract']}"]
    if a.mode == "full":
        prep_cmd = "python -B -m wp09.freeze && P14_DEVICE=cuda python -B -m wp09.jobs plan --workers 8 --elements 4 --name rca-plan.json"
    else:
        (run_dir / "rca_tasks.json").write_text(json.dumps(dict(tasks=tasks, scope=scope), indent=1), encoding="utf8")
        prep_cmd = "python -B -m wp09.freeze"
    jobs["prepare"] = C.sbatch([*acct, *dep, f"--job-name={prefix}-prepare", f"--time={rc['prepare_time']}",
                                "--kill-on-invalid-dep=yes", "slurm/cpu.sbatch", "bash", "-c", prep_cmd], cwd=run_dir)
    after_prep = f"afterok:{jobs['prepare']}"
    if not a.no_tests:
        jobs["tests"] = C.sbatch([*acct, f"--dependency={after_prep}", f"--job-name={prefix}-tests",
                                  "--time=01:00:00", "--kill-on-invalid-dep=yes", "slurm/cpu.sbatch", "bash", "-c",
                                  "python -B -m unittest discover -s tests/unit && python -B -m unittest discover -s tests"],
                                 cwd=run_dir)
    train_dep = after_prep
    gpu_exclude = ([f"--exclude={','.join(rc['exclude_nodes'])}"] if rc.get("exclude_nodes") else [])
    if a.mode == "full":
        jobs["gpucheck"] = C.sbatch([*acct, *gpu_exclude, f"--job-name={prefix}-gpucheck", "slurm/gpu_check.sbatch"], cwd=run_dir)
        train_dep += f":{jobs['gpucheck']}"
        jobs["train"] = C.sbatch([*acct, f"--dependency={train_dep}", "--kill-on-invalid-dep=yes",
                                  f"--job-name={prefix}-full", f"--partition={part}", f"--time={tlimit}", *gpu_exclude,
                                  "--array=0-3%4", "slurm/wp09_gpu.sbatch", "rca-plan.json"], cwd=run_dir)
    else:
        res = ([f"--partition={part}", "--gres=gpu:1", "--cpus-per-task=8", "--mem-per-cpu=4G", *gpu_exclude]
               if device == "cuda"
               else ["--partition=cpu_med", "--cpus-per-task=8", "--mem-per-cpu=4G"])
        jobs["train"] = C.sbatch([*acct, f"--dependency={train_dep}", "--kill-on-invalid-dep=yes",
                                  f"--job-name={prefix}-{a.mode}", f"--time={tlimit}", *res,
                                  f"--array=0-{elements - 1}", "tools/rca/rca_fits.sbatch", "rca_tasks.json", device,
                                  str(workers), str(elements)], cwd=run_dir)
    jobs["harvest"] = C.sbatch([*acct, f"--dependency=afterany:{jobs['train']}", f"--job-name={prefix}-harvest",
                                "--time=01:00:00", "slurm/cpu.sbatch", "bash", "tools/rca/harvest_job.sh", a.mode],
                               cwd=run_dir)
    meta = dict(plan, jobs=jobs, status="submitted", submitted_at=C.now(), submitted_epoch=time.time(),
                overlay=overlay, tag=a.tag, tests_skipped=a.no_tests, linked_caches=linked, errors=[], gpu_hours=None, wall_minutes=None)
    C.save_json(C.run_dir_meta(run_id) / "meta.json", meta)
    C.append_jsonl(C.run_dir_meta(run_id) / "timeline.jsonl", dict(t=C.now(), event="submitted", jobs=jobs))
    it["runs"].append(run_id)
    it["status"] = "running"
    it["notes"].append(dict(t=C.now(), text=f"staged {run_id} ({a.mode}, {n_fits} fits, est {est} GPU-h, jobs {jobs}; "
                                            f"caches: {why})"))
    import ledger as L
    L.save(led, dict(cmd="stage", run=run_id, mode=a.mode))
    print(json.dumps(dict(run_id=run_id, jobs=jobs, est_gpu_hours=est, run_dir=str(run_dir)), indent=1))
    print("Monitor it now: python3 tools/rca/monitor.py --watch   (or delegate to the run-monitor subagent)")


if __name__ == "__main__":
    main()
