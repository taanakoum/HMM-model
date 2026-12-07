#!/usr/bin/env python3
"""Monitor RCA runs on Ruche: job states, queue wait, elapsed vs time limit, fit progress and ETA, errors as they
appear, completion, GPU-hours; harvests metrics into .rca/runs/<id>/ when the harvest job ends.
Login node, stdlib only, read-only on the cluster (squeue, sacct, log files).

  python3 tools/rca/monitor.py                 # one poll of every active run
  python3 tools/rca/monitor.py --watch         # poll every monitor.poll_seconds for up to monitor.watch_minutes
  python3 tools/rca/monitor.py --run RUN_ID --watch --minutes 9
  python3 tools/rca/monitor.py --summary       # no cluster calls: last known state (used by the session hook)

Exit codes: 0 = every watched run finished (harvested or failed), 3 = still running (call again),
            4 = NEW ERROR detected (stop and diagnose before anything else), 2 = usage problem.
Run with the Bash tool's timeout >= (minutes + 1) * 60000 ms, or in the background and read the output later.
"""

import argparse
import hashlib
import json
import re
import shutil
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rca_common as C  # noqa: E402

TERMINAL = {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL",
            "DEADLINE"}
ERROR_PATTERNS = [
    (r"Traceback \(most recent call last\)", "python traceback"),
    (r"CUDA out of memory|OutOfMemoryError", "CUDA out of memory"),
    (r"oom-kill|OUT_OF_MEMORY|Out Of Memory", "host out of memory"),
    (r"DUE TO TIME LIMIT", "time limit reached"),
    (r"BAD GPU NODE: \S+", "bad GPU node"),
    (r"Frozen files changed", "freeze mismatch"),
    (r"Artifact differs from its manifest|differs from the audited", "cache/encoder checksum mismatch"),
    (r"non-finite|crossed quantiles|do not sum to 1|non-positive RUL", "invalid numbers stopped a fit"),
    (r"INTEGRITY PROBLEMS", "collect integrity problems"),
    (r"Disk quota exceeded", "disk quota"),
    (r"^FAILED \S+", "fit failed"),
    (r"CANCELLED", "job cancelled"),
    (r"ModuleNotFoundError|ImportError", "import error"),
    (r"FAILED \(failures=|FAILED \(errors=", "unit tests failed"),
]


def short(s, n=300):
    s = s.strip().replace("\n", " | ")
    return s if len(s) <= n else s[:n] + "..."


def job_state(meta):
    """{name: {'state', 'tasks': {task_id: row}}} from squeue (live) and sacct (history)."""
    ids = [str(v) for v in meta.get("jobs", {}).values() if v]
    live = C.squeue_states(ids)
    acct = C.sacct_rows(ids)
    by_name = {}
    for name, jid in meta.get("jobs", {}).items():
        tasks = {}
        for r in acct:
            if r["JobID"].split("_")[0] == str(jid):
                tasks[r["JobID"]] = dict(state=r["State"].split()[0], exit=r["ExitCode"], submit=r["Submit"],
                                         start=r["Start"], end=r["End"], elapsed=r["ElapsedRaw"], tres=r["AllocTRES"],
                                         node=r["NodeList"], limit=r["Timelimit"])
        for tid, (state, elapsed, limit, reason) in live.items():
            if tid.split("_")[0] == str(jid):
                t = tasks.setdefault(tid, {})
                t.update(state=state, elapsed_live=elapsed, limit=limit, reason=reason)
        states = {t.get("state") for t in tasks.values()} or {"UNKNOWN"}
        if states <= TERMINAL:
            agg = "FAILED" if states & (TERMINAL - {"COMPLETED"}) else "COMPLETED"
        elif "RUNNING" in states:
            agg = "RUNNING"
        else:
            agg = "PENDING" if "PENDING" in states else sorted(states)[0]
        by_name[name] = dict(state=agg, tasks=tasks)
    return by_name


def scan_logs(run_dir, prefix, seen):
    """New error lines in job logs and failing fit logs (deduplicated by content hash)."""
    new = []
    logs = sorted((run_dir / "artifacts/wp09/logs").glob("*.out"))
    for log in logs:
        try:
            text = log.read_text(errors="replace")
        except OSError:
            continue
        for pat, kind in ERROR_PATTERNS:
            for m in re.finditer(pat, text, flags=re.M):
                line_start = text.rfind("\n", 0, m.start()) + 1
                line_end = text.find("\n", m.end())
                line = text[line_start: line_end if line_end > 0 else None]
                h = hashlib.sha1(f"{log.name}|{line}".encode()).hexdigest()[:12]
                if h in seen:
                    continue
                seen.add(h)
                ctx = ""
                fm = re.match(r"FAILED (\S+/\S+/\S+/\S+/\S+) ", line)
                if fm:  # pull the tail of that fit's own log
                    ds, fold, arch, seed, role = fm.group(1).split("/")
                    flog = run_dir / f"artifacts/wp09/jobs/logs/{ds}-{fold}-{arch}-{seed}-{role}.log"
                    if flog.exists():
                        tail = flog.read_text(errors="replace").splitlines()[-12:]
                        ctx = " || ".join(tail)
                elif kind == "python traceback":
                    ctx = text[m.start(): m.start() + 1500]
                new.append(dict(t=C.now(), kind=kind, log=log.name, line=short(line), context=short(ctx, 1200)))
    return new


def progress(run_dir, meta):
    text = ""
    for log in (run_dir / "artifacts/wp09/logs").glob("*.out"):
        try:
            text += log.read_text(errors="replace")
        except OSError:
            pass
    oks = re.findall(r"^ok (\S+) (\d+)s", text, flags=re.M)
    walls = [int(w) for _, w in oks if int(w) > 0]
    fails = set(re.findall(r"^FAILED (\S+)", text, flags=re.M))
    started = set(re.findall(r"^start (\S+)", text, flags=re.M))
    results = len(list((run_dir / "artifacts/wp09/fits").rglob("*.json"))) if (run_dir / "artifacts/wp09/fits").exists() else 0
    done = max(len({t for t, _ in oks}), results)
    total = meta.get("n_fits") or 0
    newest = max([p.stat().st_mtime for p in (run_dir / "artifacts/wp09").rglob("*") if p.is_file()] or [0])
    return dict(done=done, total=total, failed=len(fails), started=len(started), fit_wall_median_s=st.median(walls) if walls else None,
                fit_wall_max_s=max(walls) if walls else None, last_activity_epoch=newest)


def gpu_hours(states, names=("train", "gpucheck")):
    g = 0.0
    for n in names:
        for t in states.get(n, {}).get("tasks", {}).values():
            if t.get("elapsed") and t.get("tres"):
                g += int(t["elapsed"]) * C.gpus_in_tres(t["tres"]) / 3600
    return round(g, 3)


def epoch(s):
    try:
        return time.mktime(time.strptime(s, "%Y-%m-%dT%H:%M:%S"))
    except (TypeError, ValueError):
        return None


def harvest(meta, run_dir, states):
    rid = meta["run_id"]
    dst = C.run_dir_meta(rid)
    hv = C.load_json(run_dir / "rca_harvest.json", {})
    m = C.load_json(run_dir / "rca_metrics.json")
    if m:
        m["fits_failed"] = hv.get("fits_failed", 0)
        names = sorted({p.read_text().strip() for p in (run_dir / "artifacts/wp09/logs").glob("gpu-name-*.txt")})
        m["gpu_names"] = names or None
        tests = states.get("tests", {}).get("state")
        m["tests"] = tests
        lk = C.load_json(run_dir / "rca_leakage.json", {"status": "missing"})
        integ = m.setdefault("integrity", {})
        integ["causality_probe"] = {k: lk.get(k) for k in ("status", "checked", "max_abs_diff_s", "reason")}
        integ["causality_failures"] = (lk.get("failures") or [])[:20]
        integ["tests_job"] = tests if not meta.get("tests_skipped") else "SKIPPED(commit verified earlier)"
        if tests == "COMPLETED":
            ok = C.load_json(C.rca_dir() / "tests_ok.json", {}) or {}
            ok[meta["commit"]] = rid
            C.save_json(C.rca_dir() / "tests_ok.json", ok)
        C.save_json(dst / "metrics.json", m)
    tm = run_dir / "rca_test_metrics.json"
    if tm.exists():
        shutil.copy2(tm, dst / "test_metrics.json")  # label-bearing: readable only inside a milestone
    subs = [epoch(t.get("submit")) for s in states.values() for t in s["tasks"].values() if t.get("submit")]
    ends = [epoch(t.get("end")) for s in states.values() for t in s["tasks"].values() if t.get("end")]
    tr = states.get("train", {}).get("tasks", {}).values()
    starts = [epoch(t.get("start")) for t in tr if t.get("start") and t.get("start") != "Unknown"]
    tsub = [epoch(t.get("submit")) for t in tr if t.get("submit")]
    subs, ends, starts, tsub = ([x for x in v if x] for v in (subs, ends, starts, tsub))
    meta.update(gpu_hours=gpu_hours(states),
                wall_minutes=round((max(ends) - min(subs)) / 60, 1) if subs and ends else None,
                train_queue_minutes=round((min(starts) - min(tsub)) / 60, 1) if starts and tsub else None,
                harvest=hv, tests=states.get("tests", {}).get("state"),
                status="harvested" if m else "failed", finished_at=C.now())
    if m and m.get("crosscheck", {}).get("status") == "MISMATCH":
        meta["errors"].append(dict(t=C.now(), kind="metrics crosscheck mismatch", line=json.dumps(m["crosscheck"])))
    if m and m.get("other_freeze_fits"):
        meta["errors"].append(dict(t=C.now(), kind="fits from another freeze present", line=str(m["other_freeze_fits"])))
    if meta["mode"] == "full" and m:
        src = C.load_json(C.rca_dir() / "cache_source.json")
        if not src and "extract" in meta.get("jobs", {}):
            C.save_json(C.rca_dir() / "cache_source.json", dict(run_id=rid, run_dir=meta["run_dir"],
                                                                 commit=meta["commit"], t=C.now()))
    if "extract" in meta.get("jobs", {}) and m and not C.load_json(C.rca_dir() / "cache_source.json"):
        C.save_json(C.rca_dir() / "cache_source.json", dict(run_id=rid, run_dir=meta["run_dir"], commit=meta["commit"],
                                                             t=C.now()))


def poll(meta, cfg):
    rid, run_dir = meta["run_id"], Path(meta["run_dir"])
    tl = C.run_dir_meta(rid) / "timeline.jsonl"
    seen = set(meta.get("_seen_errors", []))
    states = job_state(meta)
    events, alerts = [], []
    prev = meta.get("_states", {})
    for name, s in states.items():
        if prev.get(name) != s["state"]:
            events.append(f"{name} {prev.get(name, 'NEW')} -> {s['state']}")
            C.append_jsonl(tl, dict(t=C.now(), event="state", job=name, frm=prev.get(name), to=s["state"],
                                    tasks={k: v.get("state") for k, v in s["tasks"].items()}))
    meta["_states"] = {n: s["state"] for n, s in states.items()}
    new_err = scan_logs(run_dir, cfg["ruche"]["job_prefix"], seen) if run_dir.exists() else []
    for e in new_err:
        C.append_jsonl(tl, dict(event="error", **e))
    meta["errors"] = (meta.get("errors") or []) + new_err
    meta["_seen_errors"] = sorted(seen)
    pr = progress(run_dir, meta) if run_dir.exists() else {}
    tr = states.get("train", {})
    running = [t for t in tr.get("tasks", {}).values() if t.get("state") == "RUNNING"]
    lanes = max(1, len(running)) * meta.get("workers", 8)
    eta = None
    if pr.get("fit_wall_median_s") and pr.get("total"):
        remaining = max(0, pr["total"] - pr["done"] - pr["failed"])
        eta = round(remaining * pr["fit_wall_median_s"] / lanes / 60, 1)
    for t in running:
        el = C.parse_slurm_time(t.get("elapsed_live")) or 0
        lim = C.parse_slurm_time(t.get("limit"))
        if lim and el > 0.8 * lim:
            alerts.append(f"train task near its time limit ({t.get('elapsed_live')} of {t.get('limit')})")
    if tr.get("state") == "RUNNING" and pr.get("last_activity_epoch"):
        idle = (time.time() - pr["last_activity_epoch"]) / 60
        if idle > cfg["monitor"]["stall_minutes"]:
            alerts.append(f"STALLED? no file activity for {idle:.0f} min while RUNNING")
    pend = [t for s in states.values() for t in s["tasks"].values() if t.get("state") == "PENDING"]
    for t in pend:
        if t.get("reason") and ("DependencyNeverSatisfied" in t["reason"] or "Invalid" in t["reason"]):
            alerts.append(f"pending forever: {t['reason']} (scancel and restage)")
    h = states.get("harvest", {})
    finished = h.get("state") in ("COMPLETED", "FAILED") or (
        all(s["state"] in ("COMPLETED", "FAILED") for s in states.values()) and states)
    if finished and meta["status"] in C.ACTIVE:
        harvest(meta, run_dir, states)
        events.append(f"FINISHED -> {meta['status']} (GPU-h {meta.get('gpu_hours')}, wall {meta.get('wall_minutes')} min, "
                      f"train queue {meta.get('train_queue_minutes')} min, tests {meta.get('tests')})")
        C.append_jsonl(tl, dict(t=C.now(), event="finished", status=meta["status"], gpu_hours=meta.get("gpu_hours"),
                                wall_minutes=meta.get("wall_minutes")))
    elif meta["status"] == "submitted" and any(s["state"] == "RUNNING" for s in states.values()):
        meta["status"] = "running"
    line = (f"{rid} [{meta['status']}] " + ", ".join(f"{n}:{s['state']}" for n, s in states.items())
            + (f" | fits {pr.get('done')}/{pr.get('total')} failed {pr.get('failed')}" if pr else "")
            + (f" | median fit {pr['fit_wall_median_s']:.0f}s" if pr.get("fit_wall_median_s") else "")
            + (f" | ETA ~{eta} min" if eta is not None and meta["status"] in C.ACTIVE else "")
            + (f" | errors {len(meta['errors'])}" if meta.get("errors") else ""))
    meta["last_monitor"] = f"{C.now()} {line}"
    meta["progress"] = dict(pr, eta_minutes=eta)
    C.save_json(C.run_dir_meta(rid) / "meta.json", meta)
    return line, events, alerts, new_err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--no-stop-on-error", action="store_true")
    a = ap.parse_args()
    cfg = C.config()
    if a.summary:
        for m in C.active_runs():
            print(f"- {m.get('last_monitor') or m['run_id'] + ' ' + m['status'] + ' (not polled yet)'}")
        return 0
    if not C.have_slurm():
        print("squeue/sacct not available here: run on a Ruche login node", file=sys.stderr)
        return 2
    ids = [a.run] if a.run else [m["run_id"] for m in C.active_runs()]
    if not ids:
        print("no active runs")
        return 0
    minutes = a.minutes if a.minutes is not None else cfg["monitor"]["watch_minutes"]
    deadline = time.time() + 60 * minutes
    while True:
        any_active, any_new_error = False, False
        for rid in ids:
            meta = C.run_meta(rid)
            if not meta:
                print(f"{rid}: no meta")
                continue
            if meta["status"] not in C.ACTIVE and not a.run:
                continue
            line, events, alerts, new_err = poll(meta, cfg)
            print(time.strftime("%H:%M:%S"), line, flush=True)
            for e in events:
                print("   event:", e, flush=True)
            for al in alerts:
                print("   ALERT:", al, flush=True)
            for e in new_err:
                print(f"   ERROR [{e['kind']}] {e['log']}: {e['line']}", flush=True)
                if e.get("context"):
                    print(f"         context: {e['context']}", flush=True)
            any_active |= meta["status"] in C.ACTIVE
            any_new_error |= bool(new_err) or any(al.startswith(("STALLED", "pending forever")) for al in alerts)
        if any_new_error and not a.no_stop_on_error:
            print("NEW ERROR: stop and diagnose (Opus) before anything else; the run may still be going.", flush=True)
            return 4
        if not any_active:
            return 0
        if not a.watch or time.time() + cfg["monitor"]["poll_seconds"] > deadline:
            return 3
        time.sleep(cfg["monitor"]["poll_seconds"])


if __name__ == "__main__":
    sys.exit(main())
