"""Accuracy by life third for every arm and setting (IT-005): neural mean, HMM first passage, elapsed control, and the
separately reported inspection-informed and sensor-informed settings.

A forecast at time tau for a tool whose endpoint is T (= tau + true RUL) falls in the early / mid / late third of
life by tau / T. Equal-tool means: each tool's MAE per third is averaged over the inner fits that predicted it, then
over tools. Inner out-of-fold results only by default; --outer reads refit (outer-test) results and is allowed only
inside a milestone (RCA rules).

    python -B -m wp09.life_thirds [--outer]
"""

import argparse
import json

import numpy as np

from wp01.acquire import write_json
from wp02.data import ROOT

FITS = ROOT / "artifacts/wp09/fits"
INSPECTION = ROOT / "artifacts/wp09/inspection"
OUT = ROOT / "artifacts/wp09/score"
THIRDS = ("early", "mid", "late")


def thirds_of(rec, life):
    """{forecast: {overall, early, mid, late: MAE or None}} for one tool's natural-view forecast record."""
    keep = [i for i, y in enumerate(rec.get("y") or []) if y is not None and y > 0]
    if not keep:
        return None
    y = np.array([rec["y"][i] for i in keep], float)
    tau = np.array([rec["tau_s"][i] for i in keep], float)
    frac = tau / (tau + y)
    preds = {"neural": np.array([rec["mean"][i] for i in keep], float),
             "first_passage": np.array([rec["passage"][i] for i in keep], float),
             "elapsed": np.maximum(life - tau, 0.0)}
    out = {}
    for name, p in preds.items():
        err = np.abs(p - y)
        out[name] = dict(overall=float(err.mean()))
        for b, t in enumerate(THIRDS):
            sel = (frac >= b / 3) & (frac < (b + 1) / 3)
            out[name][t] = float(err[sel].mean()) if sel.any() else None
    return out


def collect(outer=False):
    """{(dataset, arch): {tool: [thirds_of(...) per fit]}} from the fit results."""
    acc = {}
    pattern = "refit.json" if outer else "inner*.json"
    for f in sorted(FITS.glob(f"*/fold*/*/seed*/{pattern}")):
        r = json.loads(f.read_bytes())
        for u, views in r["predictions"].items():
            t = thirds_of(views["physical/natural"], r["life_s"])
            if t is not None:
                acc.setdefault((r["dataset"], r["architecture"]), {}).setdefault(u, []).append(t)
    return acc


def equal_tool(per_tool):
    res = {}
    for name in ("neural", "first_passage", "elapsed"):
        res[name] = {}
        for key in ("overall", *THIRDS):
            tools = [np.mean([t[name][key] for t in fits if t[name][key] is not None])
                     for fits in per_tool.values() if any(t[name][key] is not None for t in fits)]
            res[name][key] = float(np.mean(tools)) if tools else None
    res["tools"] = len(per_tool)
    return res


def report(outer=False):
    out = {"scope": "outer test (milestone only)" if outer else "inner out-of-fold", "arms": {}, "settings": {}}
    for (ds, arch), per_tool in sorted(collect(outer).items()):
        out["arms"].setdefault(ds, {})[arch] = equal_tool(per_tool)
    for mode in ("measured", "sensor"):
        f = INSPECTION / mode / ("summary_outer.json" if outer else "summary_inner.json")
        if f.exists():
            out["settings"][f"inspection_{mode}"] = json.loads(f.read_bytes())
    stem = "life_thirds_outer" if outer else "life_thirds_inner"
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / f"{stem}.json", out)
    (OUT / f"{stem}.md").write_text(markdown(out), encoding="utf-8")
    return out


def fmt(v):
    return "-" if v is None else f"{v:,.0f}"


def markdown(out):
    L = [f"# Accuracy by life third ({out['scope']})", "",
         "Equal-tool MAE in seconds; early / mid / late = tau / endpoint in [0, 1/3), [1/3, 2/3), [2/3, 1].", ""]
    for ds, arms in out["arms"].items():
        L += [f"## {ds}", "", "| arm | forecast | overall | early | mid | late |", "|---|---|---:|---:|---:|---:|"]
        for arch, r in arms.items():
            for name in ("neural", "first_passage", "elapsed"):
                v = r[name]
                L.append(f"| {arch} | {name} | {fmt(v['overall'])} | {fmt(v['early'])} | {fmt(v['mid'])} | {fmt(v['late'])} |")
        L.append("")
    for setting, by_ds in out["settings"].items():
        for ds, v in by_ds.items():
            th = v.get("thirds", {})
            L.append(f"- **{setting}** ({ds}, reported separately): overall {fmt(v['equal_tool_mae'])} vs elapsed "
                     f"{fmt(v['equal_tool_elapsed_mae'])}; " + ", ".join(
                         f"{t} {fmt((th.get(t) or {}).get('mae'))} vs {fmt((th.get(t) or {}).get('elapsed_mae'))}"
                         for t in THIRDS))
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", action="store_true")
    a = ap.parse_args()
    print(markdown(report(a.outer)))


if __name__ == "__main__":
    main()
