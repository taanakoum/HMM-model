"""Evaluate the arms on the built label set (nonastreda-wear-v1): primary (registered smoothing) and the
isotonic alternative stored with it. Inner rotations of outer fold 0 only; no T3/T5 data enters a model.

    python -m rca_analysis.tool_lab.labels_eval
"""

import json

import numpy as np

from . import common, degradation as A, extended, framing as F, survival as B, wear as WR
from .labels_build import OUT, PRIMARY


def endpoints_from_file(variant):
    t = json.loads((OUT / "targets.json").read_bytes())
    out = {}
    for x in t["tails"]:
        if x["threshold_um"] != PRIMARY:
            continue
        T = x["endpoint_s"] if variant == "primary" else x["endpoint_iso_s"]
        out[x["tool"]] = WR.Endpoint(T, x["endpoint_kind"] == "exact" and T is not None)
    return out, t["method"]


def evaluate(data, fold, obs, ends):
    res = WR.residual_labels({u: data[u] for u in ends if u in data}, {u: e for u, e in ends.items() if u in data})
    rows = {a: [] for a in ("KM-elapsed", "constant", "P-direct", "A-est", "A-meas", "B-weibull", "RULix")}
    for r, rot in enumerate(fold["inner"]):
        train, val = rot["train"], rot["validation"]
        km = WR.km_median([ends[u].time for u in train], [ends[u].event for u in train])
        exact = WR.exact_only({u: res[u] for u in train})
        cmean = float(np.mean([np.mean(list(v.values())) for v in exact.values()]))
        direct = F.tuned_direct("nonastreda", r, data, exact, sorted(exact))
        fa = A.fit("nonastreda", r, data, obs, train, [float(data[u].tau[-1]) for u in train])
        pb, _ = B.fit_rotation("nonastreda", r, data, res, train)
        rx = F.rulix_rotation(data, exact, train, val, res)
        for u in val:
            d = data[u]
            rows["KM-elapsed"].append(F.row(r, u, d, res[u], np.maximum(km - d.tau, 0)))
            rows["constant"].append(F.row(r, u, d, res[u], np.full(len(d.ids), cmean)))
            rows["P-direct"].append(F.row(r, u, d, res[u], direct(d)))
            rows["RULix"].append(F.row(r, u, d, res[u], rx[u]))
            med, lo, hi = pb(u)
            rows["B-weibull"].append(F.row(r, u, d, res[u], med, lo, hi))
            for m, name in (("est", "A-est"), ("meas", "A-meas")):
                # A predicts first passage of its own smoothed-free wear model to W; same for both label variants
                q = np.array([p[PRIMARY] for p in A.predict_tool(fa, d, obs[u], (PRIMARY,), m, seed=r)])
                rows[name].append(F.row(r, u, d, res[u], q[:, 0], q[:, 1], q[:, 2]))
    S = {a: F.summarise(v) for a, v in rows.items()}
    for a, s in S.items():
        s["vs_km"] = F.paired(s["per_tool"], S["KM-elapsed"]["per_tool"]) if a != "KM-elapsed" else None
    return S


def main():
    rel = common.load("nonastreda")
    data = extended.build(rel, log=lambda s: None)
    fold = common.folds("nonastreda")
    obs = WR.observations("nonastreda", data)
    out, L = {}, ["# Arms on the built label set nonastreda-wear-v1 (W = 110 um)", ""]
    for variant in ("primary", "iso"):
        ends, method = endpoints_from_file(variant)
        S = evaluate(data, fold, obs, ends)
        out[variant] = S
        name = method if variant == "primary" else "iso (stored alternative)"
        tr = [ends[u].time for u in fold["train"]]
        L += [f"## endpoints: {name}; lifetime CV {np.std(tr) / np.mean(tr):.2f}", "",
              "| arm | MAE (s) | early / mid / late | vs KM [95 %] | C | cov80 |", "|---|---:|---|---|---:|---:|"]
        for a, s in S.items():
            v = s["vs_km"]
            L.append(f"| {a} | {s['equal_tool_mae']:,.0f} | {' / '.join(F.f0(x) for x in s['thirds'])} | "
                     + (f"{v['delta']:+,.0f} [{v['lo']:+,.0f}, {v['hi']:+,.0f}]" if v else "ref") + " | "
                     + (f"{s['c_index']:.2f}" if s["c_index"] is not None else "-") + " | "
                     + (f"{s['coverage80']:.0%}" if s["coverage80"] is not None else "-") + " |")
        L.append("")
    R = common.LAB / "results"
    (R / "labels_eval.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (R / "LABELS_EVAL_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
