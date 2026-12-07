"""WP09 job planning and execution for Ruche (or any machine).

Parallel design (config-major, no stage barrier):
  * a configuration is (dataset, outer fold, architecture, seed): 4 inner fits then 1 refit;
  * configurations are packed onto array elements by longest-processing-time-first balancing of
    measured (pilot) or default costs, so all elements finish at about the same time;
  * inside an element, WORKERS subprocesses (2 threads each) run concurrently; a configuration's
    refit is queued the moment its four inner fits finish, and refits are run before new inner fits.

  python -B -m wp09.jobs plan --workers 8 --target-hours 3      # writes artifacts/wp09/jobs/plan.json
  python -B -m wp09.jobs count                                  # number of array elements
  python -B -m wp09.jobs run --element I                        # one array element
  python -B -m wp09.jobs pilot                                  # time two real fits, write pilot.json
  python -B -m wp09.jobs status

Few-shot study tasks (wp09.fewshot, one fit each) are packed onto elements next to the configurations;
an element entry is either [dataset, fold, arch, seed] or ["study", task].
"""

import argparse
import heapq
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from . import paths
from .train import P, ROOT, arch_spec, result_path, task_id

JOBS = ROOT / "artifacts/wp09/jobs"
PILOT = ROOT / "artifacts/wp09/pilot.json"
DEFAULT_COST = {"nonastreda": 300.0, "matwi": 1800.0}  # seconds per inner fit before a pilot exists
PRIORITY = {"A1": 0, "A1r": 1, "A2": 2, "A0": 3, "A1c": 4, "A1t1": 5, "A1t1nc": 6, "A1x": 7, "A1w16": 8, "A1w4": 9, "F2w16": 10, "F2rw16": 11, "F2w16s": 12}  # inside an element: main model first, studies last
# A1r measured 2026-11-28 (synthetic, 1 thread, fixed epochs): inner +12-21%, refit +23-25% versus A1
ARCH_FACTOR = {"A0": 0.9, "A1": 1.0, "A1r": 1.15, "A1c": 1.0, "A2": 1.1, "A1t1": 1.6, "A1t1nc": 1.5, "A1x": 1.05, "A1w16": 1.0, "A1w4": 1.0, "F2w16": 1.15, "F2rw16": 1.15, "F2w16s": 1.15}  # VLT M2: trained encoder
# refit: more tools, but stops at the median inner best epoch; plus the registered bag of 5 fits
# (configs/wp09.json 'ensemble'), measured at about 0.3-0.5 of a fit (5 fits x 88 views of the test tools)
REFIT_FACTOR = 1.4 if P.get("ensemble", {}).get("enabled") else 1.0
CONTENTION = 1.3  # concurrent fits share memory bandwidth; a single-fit pilot underestimates


def finished(c, role, freeze):
    """A fit counts as done only if its result belongs to the current freeze."""
    path = result_path(*c, role)
    if not path.exists():
        return False
    return json.loads(path.read_bytes()).get("freeze_sha256") == freeze


def configs():
    return [(ds, k, a, s) for ds in P.get("run_datasets", P["datasets"]) for k in P["outer_folds"]
            for a in P["architectures"] if ds in arch_spec(a)[2].get("datasets", P["datasets"])
            for s in P["seeds"]]


def study_tasks():
    from .fewshot import tasks

    return tasks()


def study_done(task, freeze):
    from .fewshot import finished as f

    return f(task, freeze)


def fit_cost(ds, arch, role, base):
    return base[ds] * ARCH_FACTOR[arch] * (REFIT_FACTOR if role == "refit" else 1.0)


def base_cost():
    if PILOT.exists():
        pilot = json.loads(PILOT.read_bytes())
        dev = os.environ.get("P14_DEVICE", "cpu")
        run = paths.run_datasets()
        if pilot.get("device", "cpu") == dev and all(ds in pilot["seconds_per_inner_fit"] for ds in run):
            return {ds: float(pilot["seconds_per_inner_fit"][ds]) for ds in run}, "pilot"
        return {ds: DEFAULT_COST[ds] for ds in run}, f"default (pilot.json is for {pilot.get('device', 'cpu')})"
    return dict(DEFAULT_COST), "default"


def plan(workers, target_hours, elements=None, name="plan.json", todo=None, studies=None):
    from .fewshot import dataset

    base, source = base_cost()
    items = []
    for c in (configs() if todo is None else todo):
        ds, _, arch, _ = c
        inner = fit_cost(ds, arch, "inner", base)
        refit = fit_cost(ds, arch, "refit", base)
        # Lane time if the 4 inner fits share workers, plus the serial refit afterwards.
        items.append((4 * inner + refit, c))
    for task in (study_tasks() if studies is None else studies):
        items.append((fit_cost(dataset(task), P["studies"]["architecture"], "inner", base), ("study", task)))
    total = sum(w for w, _ in items)
    n = elements or max(1, -(-int(total * CONTENTION) // int(workers * target_hours * 3600)))
    heap = [(0.0, i, []) for i in range(n)]
    heapq.heapify(heap)
    for w, c in sorted(items, key=lambda x: (-x[0], x[1])):  # LPT
        load, i, cs = heapq.heappop(heap)
        heapq.heappush(heap, (load + w, i, cs + [list(c)]))
    bins = sorted(heap, key=lambda x: x[1])
    # parallel share of the element plus the last refit, which runs after its inner fits
    tail = {i: max((fit_cost(c[0], c[2], "refit", base) for c in cs if c[0] != "study"), default=0)
            for _, i, cs in bins}
    makespan = [CONTENTION * (load / workers + tail[i]) for load, i, _ in bins]
    out = dict(workers=workers, threads_per_worker=P["budget"]["threads_per_fit"], cost_source=source,
               base_seconds=base, elements=[cs for _, _, cs in bins],
               estimated_hours=[round(m / 3600, 2) for m in makespan],
               total_fit_hours=round(total / 3600, 1), configurations=sum(c[0] != "study" for _, c in items),
               study_tasks=sum(c[0] == "study" for _, c in items))
    JOBS.mkdir(parents=True, exist_ok=True)
    out["contention_factor"] = CONTENTION
    if (JOBS / name).exists() and name != "plan.json":
        raise FileExistsError(f"{name} exists; plans are immutable once submitted")
    (JOBS / name).write_text(json.dumps(out, indent=1), encoding="utf8")
    return out


def missing(todo, studies, freeze):
    """--only-missing: configurations with any of their 5 fits unfinished, and unfinished study fits."""
    roles = ("inner0", "inner1", "inner2", "inner3", "refit")
    return ([c for c in todo if not all(finished(c, r, freeze) for r in roles)],
            [t for t in studies if not study_done(t, freeze)])


def run_fit(ds, k, arch, seed, role):
    log = JOBS / "logs" / f"{ds}-fold{k}-{arch}-seed{seed}-{role}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    th = os.environ.get("P14_THREADS", str(P["budget"]["threads_per_fit"]))
    env = dict(os.environ, OMP_NUM_THREADS=th, MKL_NUM_THREADS=th, P14_THREADS=th, PYTHONUNBUFFERED="1")
    t = time.monotonic()
    with log.open("ab") as f:
        code = subprocess.call([sys.executable, "-B", "-m", "wp09.train", ds, str(k), arch, str(seed), role],
                               cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
    return code, time.monotonic() - t


def run_study(task):
    log = JOBS / "logs" / f"study-{task.replace('/', '-')}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    th = os.environ.get("P14_THREADS", str(P["budget"]["threads_per_fit"]))
    env = dict(os.environ, OMP_NUM_THREADS=th, MKL_NUM_THREADS=th, P14_THREADS=th, PYTHONUNBUFFERED="1")
    t = time.monotonic()
    with log.open("ab") as f:
        code = subprocess.call([sys.executable, "-B", "-m", "wp09.fewshot", "run", task],
                               cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
    return code, time.monotonic() - t


def run_element(index, workers=None, plan_name="plan.json", freeze=None):
    p = json.loads((JOBS / plan_name).read_bytes())
    workers = workers or p["workers"]
    entries = [tuple(c) for c in p["elements"][index]]
    cs = [c for c in entries if c[0] != "study"]
    pending_inner = {c: 4 for c in cs}
    # A1 (main model) first, then A1r, A2, A0, A1c, then studies: if time runs out, the most useful fits exist
    queue = [(c, f"inner{r}") for c in sorted(cs, key=lambda c: (PRIORITY.get(c[2], 9), c)) for r in range(4)]
    queue += [(c, "study") for c in entries if c[0] == "study"]
    refits, failed, done = [], [], []
    print(f"element {index}: {len(cs)} configurations, {workers} workers", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        running = {}
        while queue or refits or running:
            while len(running) < workers and (refits or queue):
                c, role = refits.pop(0) if refits else queue.pop(0)
                done_before = study_done(c[1], freeze) if role == "study" else finished(c, role, freeze)
                if done_before:  # finished earlier under this freeze: resume
                    running[pool.submit(lambda: (0, 0.0))] = (c, role)
                elif role == "study":
                    running[pool.submit(run_study, c[1])] = (c, role)
                else:
                    running[pool.submit(run_fit, *c, role)] = (c, role)
            completed, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in completed:
                c, role = running.pop(fut)
                code, wall = fut.result()
                name = f"study/{c[1]}" if role == "study" else task_id(*c, role)
                if code == 0:
                    done.append(name)
                    print(f"ok {name} {wall:.0f}s", flush=True)
                    if role not in ("refit", "study"):
                        pending_inner[c] -= 1
                        if pending_inner[c] == 0:
                            refits.append((c, "refit"))
                else:
                    failed.append(name)
                    print(f"FAILED {name} exit {code} (log artifacts/wp09/jobs/logs)", flush=True)
    print(f"element {index}: {len(done)} done, {len(failed)} failed", flush=True)
    return 1 if failed else 0


def pilot():
    """Time one real inner fit per dataset (A2, fold 0, seed 0) at contract ceilings."""
    out = {}
    for ds in paths.run_datasets():
        c = (ds, 0, "A2", 0)
        if not result_path(*c, "inner0").exists():
            code, _ = run_fit(*c, "inner0")
            if code:
                raise SystemExit(f"pilot fit failed for {ds}; see artifacts/wp09/jobs/logs")
        r = json.loads(result_path(*c, "inner0").read_bytes())
        out[ds] = r["wall_s"] / ARCH_FACTOR["A2"]  # single fit; plan() adds CONTENTION
    PILOT.parent.mkdir(parents=True, exist_ok=True)
    PILOT.write_text(json.dumps(dict(seconds_per_inner_fit=out, device=os.environ.get("P14_DEVICE", "cpu"),
                                     measured=time.strftime("%Y-%m-%d %H:%M"),
                                     host=os.uname().nodename if hasattr(os, "uname") else "windows"), indent=1),
                     encoding="utf8")
    print(json.dumps(out))


def status():
    from . import paths
    from .train import check_freeze

    if not paths.FREEZE.exists():
        print("WP09: no freeze yet (extraction or prepare job still pending/running)")
        return 0, len(configs()) * 5
    freeze = check_freeze()
    expected = done = stale = 0
    for c in configs():
        for role in ("inner0", "inner1", "inner2", "inner3", "refit"):
            expected += 1
            ok = finished(c, role, freeze)
            done += ok
            stale += (not ok) and result_path(*c, role).exists()
    print(f"WP09 fits: {done}/{expected} complete under freeze {freeze[:12]}; {stale} from another freeze")
    from .fewshot import result_path as study_path

    st = study_tasks()
    sd = sum(study_done(t, freeze) for t in st)
    old = sum((not study_done(t, freeze)) and study_path(t).exists() for t in st)
    print(f"few-shot study fits: {sd}/{len(st)} complete; {old} from another freeze")
    return done + sd, expected + len(st)


def main():
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--workers", type=int, default=8)
    pl.add_argument("--target-hours", type=float, default=3.0)
    pl.add_argument("--elements", type=int)
    pl.add_argument("--per-config", action="store_true", help="one configuration per element (fastest wall time)")
    pl.add_argument("--only-missing", action="store_true", help="skip configurations whose 5 fits are complete")
    pl.add_argument("--name", default="plan.json")
    cn = sub.add_parser("count")
    cn.add_argument("--name", default="plan.json")
    r = sub.add_parser("run")
    r.add_argument("--element", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", -1)))
    r.add_argument("--workers", type=int)
    r.add_argument("--plan", default="plan.json")
    sub.add_parser("pilot")
    sub.add_parser("status")
    x = a.parse_args()
    if x.cmd == "plan":
        todo, studies = configs(), study_tasks()
        if x.only_missing:
            from .train import check_freeze

            todo, studies = missing(todo, studies, check_freeze())
        # per-config: one configuration per element, plus study fits packed `workers` to an element
        n = len(todo) + -(-len(studies) // x.workers) if x.per_config else x.elements
        p = plan(x.workers, x.target_hours, n or None, x.name, todo, studies)
        print(json.dumps({k: p[k] for k in ("cost_source", "base_seconds", "estimated_hours", "total_fit_hours")}))
    elif x.cmd == "count":
        print(len(json.loads((JOBS / x.name).read_bytes())["elements"]))
    elif x.cmd == "run":
        if x.element < 0:
            raise SystemExit("--element missing and SLURM_ARRAY_TASK_ID unset")
        from .train import check_freeze

        raise SystemExit(run_element(x.element, x.workers, x.plan, check_freeze()))
    elif x.cmd == "pilot":
        pilot()
    else:
        status()


if __name__ == "__main__":
    main()
