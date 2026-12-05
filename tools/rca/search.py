#!/usr/bin/env python3
"""AutoML-style multi-fidelity search (successive halving) over the human-approved space in rca_search_space.json.

Rungs (cheap to expensive):  smoke (2 inner fits)  ->  proxy (calibrated scope)  ->  confirm (proxy scope on seeds
NOT used for selection, candidate vs incumbent). At each rung only the top 1/eta candidates by the composite objective
J survive (J = natural MAE + modality-fragility, memorisation, miscalibration and first-passage penalties; any
integrity failure removes the candidate). The confirmation rung guards against the winner's curse: the selected
candidate must still beat the incumbent on fresh seeds through compare.py (IMPROVED) before it may be committed.

Each candidate is an overlay of configs/wp09.json keys staged by stage.py; no code changes, so the commit's earlier
passing test suite is reused (--no-tests). The search belongs to an open HYPERPARAMETERS (or ARCHITECTURE) iteration.

  python3 tools/rca/search.py new --name S1 [--n 9] [--seed 0] [--include-incumbent]
  python3 tools/rca/search.py launch --name S1          # stages the current rung for every live candidate
  python3 tools/rca/search.py promote --name S1         # after monitor.py harvested the rung: rank, cut, next rung
  python3 tools/rca/search.py report --name S1
"""

import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rca_common as C  # noqa: E402

RUNGS = ("smoke", "proxy", "confirm")


def space():
    s = C.load_json(C.root() / "rca_search_space.json")
    if not s or not s.get("params"):
        raise SystemExit("rca_search_space.json missing or empty (the user approves the space)")
    return s


def sample(p, rng):
    t = p["type"]
    if t == "log":
        return float(math.exp(rng.uniform(math.log(p["low"]), math.log(p["high"]))))
    if t == "uniform":
        return float(rng.uniform(p["low"], p["high"]))
    if t == "int":
        return int(rng.randint(p["low"], p["high"]))
    if t == "choice":
        return rng.choice(p["values"])
    raise SystemExit(f"unknown param type {t}")


def path(name):
    return C.rca_dir() / "search" / f"{name}.json"


def stage(c, mode, extra):
    cmd = [sys.executable, str(Path(__file__).parent / "stage.py"), "--mode", mode, "--overlay", json.dumps(c["overlay"]),
           "--tag", c["tag"], "--no-tests", *extra]
    r = subprocess.run(cmd, cwd=C.root(), capture_output=True, text=True)
    if r.returncode != 0:
        return None, (r.stderr or r.stdout).strip()[-600:]
    try:
        return json.loads(r.stdout[: r.stdout.rindex("}") + 1])["run_id"], None
    except (ValueError, KeyError):
        return None, r.stdout[-600:]


def j_of(run_id):
    m = C.load_json(C.run_dir_meta(run_id) / "metrics.json")
    if not m:
        return None, "not harvested"
    ig = m.get("integrity") or {}
    if not ig.get("leakage_ok") or (ig.get("causality_probe") or {}).get("status") != "ok" or m.get("fits_failed"):
        return None, "integrity/failed fits"
    js = [s.get("objective_J") for s in m["summary"].values() if s.get("objective_J") is not None]
    return (sum(js) / len(js), None) if js else (None, "no objective")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("new", "launch", "promote", "report"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--include-incumbent", action="store_true", default=True)
    a = ap.parse_args()
    sp = space()
    eta = sp.get("eta", 3)
    if a.cmd == "new":
        it = C.current_iteration()
        if not it or it["class"] not in ("HYPERPARAMETERS", "ARCHITECTURE", "TRAINING_SETUP"):
            raise SystemExit("open a HYPERPARAMETERS/ARCHITECTURE/TRAINING_SETUP iteration first")
        if path(a.name).exists():
            raise SystemExit("search exists")
        rng = random.Random(a.seed)
        n = a.n or sp.get("n", 9)
        cands = []
        if a.include_incumbent:
            cands.append(dict(id="c0", overlay={}, note="incumbent (current committed values)"))
        while len(cands) < n:
            ov = {k: sample(p, rng) for k, p in sp["params"].items() if rng.random() < sp.get("p_change", 0.6)}
            if ov and ov not in [c["overlay"] for c in cands]:
                cands.append(dict(id=f"c{len(cands)}", overlay=ov))
        for c in cands:
            c.update(tag=f"{a.name}:{c['id']}", alive=True, runs={}, J={})
        C.save_json(path(a.name), dict(name=a.name, iteration=it["id"], commit=C.head_commit(), eta=eta, rung=0,
                                       candidates=cands, created=C.now(), seed=a.seed))
        print(json.dumps([{k: c[k] for k in ("id", "overlay")} for c in cands], indent=1))
        return
    S = C.load_json(path(a.name))
    if not S:
        raise SystemExit("no such search")
    rung = RUNGS[S["rung"]]
    if a.cmd == "launch":
        live = [c for c in S["candidates"] if c["alive"]]
        if rung == "confirm":
            cal = C.load_json(C.rca_dir() / "calibration.json") or {}
            used = set(cal.get("seeds", [0]))
            fresh = [s for s in (1, 2, 3, 4) if s not in used][:2]
            extra = ["--seeds", ",".join(map(str, fresh))]
            mode = "proxy"
            incumbent = next(c for c in S["candidates"] if c["id"] == "c0")
            if incumbent not in live:
                live = [incumbent] + live
        else:
            mode, extra = rung, []
        for c in live:
            if rung in c["runs"]:
                continue
            rid, err = stage(c, mode, extra)
            if rid:
                c["runs"][rung] = rid
                print(f"{c['id']} {rung}: staged {rid}")
            else:
                print(f"{c['id']} {rung}: NOT staged: {err}")
        C.save_json(path(a.name), S)
        print("Monitor with tools/rca/monitor.py --watch, then search.py promote")
    elif a.cmd == "promote":
        live = [c for c in S["candidates"] if c["alive"] and rung in c["runs"]]
        missing = [c["id"] for c in live if C.run_meta(c["runs"][rung]).get("status") in C.ACTIVE]
        if missing:
            raise SystemExit(f"still running: {missing}")
        for c in live:
            j, why = j_of(c["runs"][rung])
            c["J"][rung] = j
            if j is None:
                c["alive"], c["dropped"] = False, f"{rung}: {why}"
        ranked = sorted([c for c in live if c["alive"]], key=lambda c: c["J"][rung])
        if rung == "confirm":
            inc = next(c for c in S["candidates"] if c["id"] == "c0")
            best = next((c for c in ranked if c["id"] != "c0"), None)
            if best is None:
                print("no candidate survived")
                return
            import compare
            res = compare.compare(best["runs"]["confirm"], inc["runs"]["confirm"])
            S["result"] = dict(winner=best["id"], overlay=best["overlay"], verdict=res["verdict"], lines=res["lines"])
            print(json.dumps(S["result"], indent=1))
            print("If IMPROVED: commit exactly these values in configs/wp09.json (+ DECISIONS.md entry), stage a proxy on "
                  "the commit, evaluate and close as usual. Otherwise record the search as negative evidence.")
        else:
            keep = max(1, math.ceil(len(ranked) / S["eta"]))
            for c in ranked[keep:]:
                c["alive"], c["dropped"] = False, f"{rung}: rank {ranked.index(c) + 1}/{len(ranked)}"
            S["rung"] += 1
            print(f"kept {[c['id'] for c in ranked[:keep]]} for rung {RUNGS[S['rung']]}; run search.py launch")
        C.save_json(path(a.name), S)
    else:
        for c in S["candidates"]:
            print(f"{c['id']} alive={c['alive']} J={c['J']} overlay={c['overlay']} {c.get('dropped', '')}")
        print("result:", json.dumps(S.get("result")))


if __name__ == "__main__":
    main()
