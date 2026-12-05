"""Zero-shot vs few-shot on unseen tools (configs/wp09.json 'studies' and 'adaptation').

Two leakage-free studies (sealed forecasts, scored only after the WP09 unlock):
  cross/<target>/k<k>  MATWI: forecast one RVS304 tool from a model trained on the CK45 tools plus k
                       complete RVS304 lives (k = 0 is zero-shot). The target tool is never seen.
  curve/fold<f>/n<n>   Nonastreda: forecast fold f's test tools from a model trained on n tools.
One target-exposed diagnostic (no unlock needed; inner validation tools are outer-training tools):
  adaptation           per-tool bias / fine-tune / label-endpoint after k labelled pass ends, written
                       by every inner fit (wp09.train) and summarised here.

  python -B -m wp09.fewshot list
  python -B -m wp09.fewshot run cross/Set12/k1
  python -B -m wp09.fewshot score --part adaptation      # inner fits only
  python -B -m wp09.fewshot score --part studies         # requires configs/wp09-unlock.json
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np

from wp01.acquire import sha, write_json
from wp02.data import CLOCK, Release, load_series
from . import paths
from .train import OUT, P, acquire, check_freeze

STUDY_OUT = OUT / "studies"
REPORT = OUT.parent / "score"
S = P["studies"]


def order(prefix, tools):
    return sorted(tools, key=lambda u: hashlib.sha256(f"{prefix}|{u}".encode()).digest())


def groups(release=None):
    """MATWI (CK45 tools, RVS304 tools) from the release's physical context."""
    ctx = (release or Release()).read("matwi/physical-context.json")
    mat = {u: (v["material"] or "").replace(" ", "").upper() for u, v in ctx.items()}
    return sorted(u for u, m in mat.items() if m == "CK45"), sorted(u for u, m in mat.items() if m == "RVS304")


def cross_split(target, ck, rvs, k):
    if target not in rvs or k > len(rvs) - 1:
        raise ValueError("Invalid cross-tool few-shot task")
    monitor = order(f"wp09-fewshot-monitor|{target}", ck)[0]
    extra = order(f"wp09-fewshot-order|{target}", [u for u in rvs if u != target])[:k]
    return dict(fit=sorted(set(ck) - {monitor}) + sorted(extra), monitor=[monitor], predict=[target],
                sealed=bool(P.get("seal_test", True)))


def curve_split(f, train, test, n):
    monitor = order(f"wp09-curve-monitor|{f}", train)[0]
    fit = order(f"wp09-curve-order|{f}", [u for u in train if u != monitor])[:n]
    if len(fit) != n:
        raise ValueError("Not enough training tools for this curve size")
    return dict(fit=sorted(fit), monitor=[monitor], predict=sorted(test), sealed=bool(P.get("seal_test", True)))


def tasks(release=None):
    rel = release or Release()
    out = []
    run = P.get("run_datasets", P["datasets"])
    if "cross_tool_matwi" in S and "matwi" in run:
        _, rvs = groups(rel)
        out += [f"cross/{t}/k{k}" for t in rvs for k in S["cross_tool_matwi"]["shots"]]
    if "curve_nonastreda" in S and "nonastreda" in run:
        out += [f"curve/fold{f}/n{n}" for f in P["outer_folds"] for n in S["curve_nonastreda"]["sizes"]]
    return out


def dataset(task):
    return "matwi" if task.startswith("cross/") else "nonastreda"


def split_for(task, release=None):
    rel = release or Release()
    kind, a, b = task.split("/")
    if kind == "cross":
        ck, rvs = groups(rel)
        return cross_split(a, ck, rvs, int(b[1:]))
    fold = rel.read("nonastreda/folds.json")[int(a[4:])]
    return curve_split(int(a[4:]), fold["train"], fold["test"], int(b[1:]))


def result_path(task):
    return STUDY_OUT / f"{task}.json"


def finished(task, freeze):
    p = result_path(task)
    return p.exists() and json.loads(p.read_bytes()).get("freeze_sha256") == freeze


def load(ds, sp):
    """Series for every involved tool; targets and endpoints of fit and monitor tools ONLY."""
    seen = sp["fit"] + sp["monitor"]
    if set(seen) & set(sp["predict"]):
        raise ValueError("A forecast tool is in the training scope")
    cache = paths.descriptor_cache() / ds
    manifest = json.loads((cache / "manifest.json").read_bytes())
    units = seen + sp["predict"]
    for u in units:
        if sha(cache / f"{u}.npz") != manifest["sha256"][u]:
            raise ValueError(f"Changed descriptor cache {ds} {u}")
    series = load_series(cache, units)
    raw = Release().read(f"{ds}/{CLOCK[ds]}/targets.json")
    tails = {r["tool"]: r for r in raw["tails"] if r["tool"] in seen}
    ids = {str(e) for u in seen for e in series[u].ids}
    labels = {r["event_id"]: r["rul_s"] for r in raw["landmarks"] if r["event_id"] in ids and r["rul_valid"]}
    del raw
    return series, tails, labels


def run(task, skip_freeze=False):
    from .train import fit_and_forecast, report_labels_for, threads

    freeze = None if skip_freeze else check_freeze()
    dest = result_path(task)
    if dest.exists():
        if json.loads(dest.read_bytes()).get("freeze_sha256") == freeze:
            return "skipped"
        raise RuntimeError(f"{dest} exists from another freeze; move it away before rerunning")
    lock = acquire(dest)
    if lock is None:
        raise RuntimeError(f"{dest} is being computed by another process (lock held)")
    try:
        import torch

        paths.use_all_tool_caches()
        from wp07_repair.inputs import events_for

        torch.set_num_threads(threads())
        ds = dataset(task)
        sp = split_for(task)
        series, tails, labels = load(ds, sp)
        events = events_for(ds, series)
        fold = dict(train=sp["fit"] + sp["monitor"])
        report = report_labels_for(ds, sp["predict"], series)
        result, _ = fit_and_forecast(ds, -1, S["architecture"], S["seed"], "study", fold, series, tails, labels,
                                     events, split=sp, report_labels=report)
        result.update(task=task, study=task.split("/")[0], freeze_sha256=freeze, protocol_sha256=sha(paths.ROOT / "configs/wp09.json"))
        if sp["sealed"] and any("y" in v for vs in result["predictions"].values() for v in vs.values()):
            raise AssertionError("Sealed study output carries labels")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        write_json(tmp, result)
        tmp.replace(dest)
        return f"done {result['wall_s']:.0f}s"
    finally:
        lock.unlink(missing_ok=True)


# ----------------------------------------------------------------------------------------- scoring

def adaptation_summary(rows, query_from=None):
    """Equal-tool MAE on pass ends with operation >= query_from, identical points for every method."""
    q0 = query_from or P["adaptation"]["query_from_operation"]
    acc = {}
    for r in rows:
        for u, a in (r.get("adaptation") or {}).items():
            y = r["predictions"][u]["physical/natural"]["y"]
            keep = [i for i, (op, v) in enumerate(zip(a["ops"], y)) if op >= q0 and v is not None and v > 0]
            if not keep:
                continue
            yy = np.array([y[i] for i in keep])
            key = (r["dataset"], r["architecture"])

            def mae(pred):
                return float(np.mean(np.abs(np.asarray(pred)[keep] - yy)))

            acc.setdefault(key, {}).setdefault("zero_shot", {}).setdefault(u, []).append(mae(a["zero"]))
            for shot in P["adaptation"]["shots"]:
                rec = a.get(f"k{shot}", {})
                for m in ("bias", "finetune", "label_endpoint"):
                    if m in rec:
                        acc[key].setdefault(f"{m}_k{shot}", {}).setdefault(u, []).append(mae(rec[m]))
    out = {}
    for (ds, arch), methods in acc.items():
        common = set.intersection(*(set(v) for v in methods.values()))
        out.setdefault(ds, {})[arch] = {
            m: dict(equal_tool_mae_s=float(np.mean([np.mean(v[u]) for u in sorted(common)])), tools=len(common))
            for m, v in methods.items()}
    return out


def study_summary(rows, labels_of):
    """Per study and shot/size: equal-tool MAE of A1 and of controls fitted on the same fit tools."""
    out = {}
    for r in rows:
        kind, a, b = r["task"].split("/")
        ds = r["dataset"]
        y, tails_all = labels_of(ds)
        fit_life = float(np.mean([tails_all[u]["endpoint_s"] for u in r["fit_scope"]]))
        for u, vs in r["predictions"].items():
            p = vs["physical/natural"]
            keep = [i for i, e in enumerate(p["events"]) if e in y]
            if not keep:
                continue
            yy = np.array([y[p["events"][i]] for i in keep])
            tau = np.array([p["tau_s"][i] for i in keep])
            row = out.setdefault(kind, {}).setdefault(b, {})
            row.setdefault("model", {})[u] = float(np.mean(np.abs(np.asarray(p["mean"])[keep] - yy)))
            row.setdefault("elapsed_life", {})[u] = float(np.mean(np.abs(np.maximum(0, fit_life - tau) - yy)))
    return {kind: {b: {arm: dict(equal_tool_mae_s=float(np.mean(list(v.values()))), per_tool=v)
                       for arm, v in d.items()} for b, d in sorted(by.items())} for kind, by in out.items()}


def score(part):
    from .score import collect, unlocked

    if part == "adaptation":
        res = dict(namespace=P["adaptation"]["namespace"], caveat=P["adaptation"]["caveat"],
                   summary=adaptation_summary(collect("inner")),
                   # unsealed run: the refits also adapted to their (unseen) outer test tools
                   test_tools=adaptation_summary([r for r in collect("test") if r.get("adaptation")]))
        write_json(REPORT / "adaptation.json", res)
        return res
    unlock = unlocked()
    freeze = sha(paths.FREEZE)
    rows = [json.loads(result_path(t).read_bytes()) for t in tasks() if result_path(t).exists()]
    if any(r.get("freeze_sha256") != freeze for r in rows):
        raise SystemExit("Study results from another freeze are present")
    cache = {}

    def labels_of(ds):
        if ds not in cache:
            raw = Release().read(f"{ds}/{CLOCK[ds]}/targets.json")
            cache[ds] = ({r["event_id"]: r["rul_s"] for r in raw["landmarks"] if r["rul_valid"] and r["rul_s"] > 0},
                         {r["tool"]: r for r in raw["tails"]})
        return cache[ds]

    res = dict(scope="studies (post-unlock)", unlock=unlock, freeze_sha256=freeze, fits=len(rows),
               expected=len(tasks()), summary=study_summary(rows, labels_of))
    write_json(REPORT / "studies.json", res)
    return res


def main():
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("task")
    sc = sub.add_parser("score")
    sc.add_argument("--part", choices=("adaptation", "studies"), required=True)
    x = a.parse_args()
    if x.cmd == "list":
        print("\n".join(tasks()))
    elif x.cmd == "run":
        t = time.monotonic()
        print(x.task, run(x.task), f"{time.monotonic() - t:.0f}s", flush=True)
    else:
        print(json.dumps(score(x.part)["summary"], indent=1))


if __name__ == "__main__":
    main()
