"""Addendum (LABEL_REGISTRATION.md section 9): can the photos replace measured wear? Nonastreda, real images.

    python -m rca_analysis.tool_lab.image_wear

Image features: wp02.data.roi_summary (the project's own 19-value photo summary) of raw/nonastreda/tool/<rid>.jpg,
cached under artifacts/tool_lab/. Wear estimators P (force), I (photo), PI (both) feed framing A unchanged.
"""

import csv
import json

import numpy as np

from wp01.acquire import sha
from wp02.data import roi_summary

from . import common, degradation as A, extended, framing as F, harness as H, wear as WR

GRID, PRIMARY = WR.GRID["nonastreda"], WR.PRIMARY["nonastreda"]


def image_features(data):
    cache = common.CACHE / common._code_hash() / "nonastreda_img.npz"
    tools = sorted(data)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as f:
            if all(u in f.files and len(f[u]) == len(data[u].ids) for u in tools):
                return {u: f[u] for u in tools}
    folder = common.raw_root() / "raw/nonastreda/tool"
    out = {}
    for u in tools:
        rows = []
        for e in data[u].ids:
            p = folder / (str(e).removesuffix("/end") + ".jpg")
            rows.append(roi_summary(p, None) if p.exists() else np.full(19, np.nan))
        out[u] = np.asarray(rows, float)
    np.savez_compressed(cache, **out)
    return out


def stage_endpoints(data):
    """Lifetime of 'first dulled' and of a smoothed 'first pass from which 2 of the next 3 are dulled'."""
    lab = {r["id"]: r["image_label"] for r in csv.DictReader(open(common.raw_root() / "raw/nonastreda/labels.csv"))}
    first, smooth = {}, {}
    for u, d in data.items():
        st = [lab.get(str(e).removesuffix("/end")) for e in d.ids]
        dull = np.array([s == "dulled" for s in st])
        i = np.flatnonzero(dull)
        if len(i):
            first[u] = float(d.tau[i[0]])
        for k in range(len(dull)):
            if dull[k:k + 3].sum() >= 2:
                smooth[u] = float(d.tau[k])
                break
    return first, smooth


def main():
    rel = common.load("nonastreda")
    data = extended.build(rel, log=lambda s: None)
    fold = common.folds("nonastreda")
    obs = WR.observations("nonastreda", data)
    H.IMAGE_FEATURES.update(image_features(data))
    ends = {W: WR.endpoints(data, obs, W) for W in GRID}
    res = {W: WR.residual_labels(data, ends[W]) for W in GRID}
    arms = {"A-est": "P", "A-img": "I", "A-fi": "PI"}
    rows = {W: {a: [] for a in ["KM-elapsed", "A-meas", *arms]} for W in GRID}
    wear = {a: [] for a in arms}
    diag = []
    for r, rot in enumerate(fold["inner"]):
        train, val = rot["train"], rot["validation"]
        span = [float(data[u].tau[-1]) for u in train]
        fits = {a: A.fit("nonastreda", r, data, obs, train, span, arm=m) for a, m in arms.items()}
        diag.append({a: dict(beta=f.beta, s_est=f.s_est, penalty=f.penalty) for a, f in fits.items()})
        for a, f in fits.items():
            for u in val:
                idx, y = H.labelled(data[u], obs[u])
                est = f.estimate(data[u])[idx]
                k = np.isfinite(est)
                wear[a].append((u, y[k], est[k]))
        preds = {a: {u: A.predict_tool(f, data[u], obs[u], GRID, "est", seed=r) for u in val} for a, f in fits.items()}
        meas = {u: A.predict_tool(fits["A-est"], data[u], obs[u], GRID, "meas", seed=r) for u in val}
        for W in GRID:
            e = {u: ends[W][u] for u in train}
            km = WR.km_median([x.time for x in e.values()], [x.event for x in e.values()])
            for u in val:
                d = data[u]
                rows[W]["KM-elapsed"].append(F.row(r, u, d, res[W][u], np.maximum(km - d.tau, 0)))
                q = np.array([p[W] for p in meas[u]])
                rows[W]["A-meas"].append(F.row(r, u, d, res[W][u], q[:, 0], q[:, 1], q[:, 2]))
                for a in arms:
                    q = np.array([p[W] for p in preds[a][u]])
                    rows[W][a].append(F.row(r, u, d, res[W][u], q[:, 0], q[:, 1], q[:, 2]))
    out = dict(wear={}, thresholds={}, diag=diag)
    for a, items in wear.items():
        y = np.concatenate([i[1] for i in items])
        e = np.concatenate([i[2] for i in items])
        out["wear"][a] = dict(mae=float(np.mean([np.mean(np.abs(i[2] - i[1])) for i in items])),
                              r2=float(1 - np.mean((e - y) ** 2) / np.var(y)))
    for W in GRID:
        S = {a: F.summarise(v) for a, v in rows[W].items()}
        for a, s in S.items():
            s["vs_km"] = F.paired(s["per_tool"], S["KM-elapsed"]["per_tool"]) if a != "KM-elapsed" else None
        out["thresholds"][W] = S
    first, smooth = stage_endpoints(data)
    tr = fold["train"]

    def cv(v):
        v = np.array([v[u] for u in tr if u in v])
        return float(v.std() / v.mean()), len(v)
    out["label_cv"] = dict(first_dulled=cv(first), smoothed_dulled=cv(smooth),
                           wear_110=cv({u: x.time for u, x in ends[PRIMARY].items() if x.event}))
    R = common.LAB / "results"
    (R / "image_wear.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    L = ["# Addendum: photos as the wear sensor (Nonastreda, LABEL_REGISTRATION.md section 9)", "",
         "| wear estimator | MAE (um) | R² |", "|---|---:|---:|"]
    L += [f"| {a} | {v['mae']:.1f} | {v['r2']:.2f} |" for a, v in out["wear"].items()]
    for W, S in out["thresholds"].items():
        L += ["", f"### W = {W:.0f} um" + (" (primary)" if W == PRIMARY else ""), "",
              "| arm | MAE (s) | early / mid / late | vs KM [95 %] | C | cov80 |", "|---|---:|---|---|---:|---:|"]
        for a, s in S.items():
            v = s["vs_km"]
            L.append(f"| {a} | {s['equal_tool_mae']:,.0f} | {' / '.join(F.f0(x) for x in s['thirds'])} | "
                     + (f"{v['delta']:+,.0f} [{v['lo']:+,.0f}, {v['hi']:+,.0f}]" if v else "ref") + " | "
                     + (f"{s['c_index']:.2f}" if s["c_index"] is not None else "-") + " | "
                     + (f"{s['coverage80']:.0%}" if s["coverage80"] is not None else "-") + " |")
    L += ["", "Lifetime CV over the 8 tools: " + ", ".join(f"{k} {v[0]:.2f} (n={v[1]})" for k, v in out["label_cv"].items())]
    (R / "IMAGE_WEAR_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
