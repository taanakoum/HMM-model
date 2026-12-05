#!/usr/bin/env python3
"""Run one element of an RCA fit list on a compute node (inside tools/rca/rca_fits.sbatch).

Element i of E takes tasks[i::E] (an even spread of folds/archs), runs WORKERS fits side by side with
`python -B -m wp09.train <ds> <fold> <arch> <seed> <role>` exactly as wp09.jobs.run_fit does (same log files under
artifacts/wp09/jobs/logs), and prints `start/ok/FAILED <task>` lines that tools/rca/monitor.py parses.
A refit in the list waits until its 4 inner fits exist. Finished fits of the current freeze are skipped by wp09.train.

  python -B tools/rca/run_fits.py rca_tasks.json --element 0 --elements 2 --workers 8
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path


def task_id(ds, k, arch, seed, role):
    return f"{ds}/fold{k}/{arch}/seed{seed}/{role}"


def run(t, threads):
    ds, k, arch, seed, role = t
    log = Path("artifacts/wp09/jobs/logs") / f"{ds}-fold{k}-{arch}-seed{seed}-{role}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, P14_THREADS=threads, PYTHONUNBUFFERED="1")
    start = time.monotonic()
    with log.open("ab") as f:
        code = subprocess.call([sys.executable, "-B", "-m", "wp09.train", ds, str(k), arch, str(seed), role],
                               stdout=f, stderr=subprocess.STDOUT, env=env)
    return code, time.monotonic() - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks")
    ap.add_argument("--element", type=int, required=True)
    ap.add_argument("--elements", type=int, required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    tasks = [tuple(t) for t in json.loads(Path(a.tasks).read_text())["tasks"]]
    mine = tasks[a.element::a.elements]
    inner = [t for t in mine if t[4] != "refit"]
    refit = [t for t in mine if t[4] == "refit"]
    threads = os.environ.get("P14_THREADS", "1")
    print(f"element {a.element}/{a.elements}: {len(mine)} fits, {a.workers} workers, threads {threads}", flush=True)
    failed, done = [], []
    queue = list(inner)
    pending_refit = list(refit)
    with ThreadPoolExecutor(a.workers) as pool:
        running = {}
        while queue or pending_refit or running:
            ready = [t for t in pending_refit
                     if all(Path(f"artifacts/wp09/fits/{t[0]}/fold{t[1]}/{t[2]}/seed{t[3]}/inner{r}.json").exists()
                            for r in range(4))]
            for t in ready:
                pending_refit.remove(t)
                queue.insert(0, t)
            if not running and not queue and pending_refit:
                for t in pending_refit:
                    print(f"FAILED {task_id(*t)} exit 99 (its inner fits are missing)", flush=True)
                    failed.append(t)
                break
            while len(running) < a.workers and queue:
                t = queue.pop(0)
                print(f"start {task_id(*t)} {time.strftime('%H:%M:%S')}", flush=True)
                running[pool.submit(run, t, threads)] = t
            if not running:
                time.sleep(5)
                continue
            completed, _ = wait(running, timeout=30, return_when=FIRST_COMPLETED)
            for fut in completed:
                t = running.pop(fut)
                code, wall = fut.result()
                if code == 0:
                    done.append(t)
                    print(f"ok {task_id(*t)} {wall:.0f}s", flush=True)
                else:
                    failed.append(t)
                    print(f"FAILED {task_id(*t)} exit {code} (log artifacts/wp09/jobs/logs)", flush=True)
    print(f"element {a.element}: {len(done)} done, {len(failed)} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
