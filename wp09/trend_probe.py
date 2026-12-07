"""RCA IT-005 discriminator: does recent force history (trends, cumulative usage) carry RUL information that the
current inputs miss, and does it explain the model's errors? Diagnostic only: nothing here is used by a model.

Two tests, on inner splits only (outer-test tools never enter; labels of inner fit / validation tools only):
  ridge     for every inner fit of the reference extract, a tool-balanced ridge (the registered control's
            weighting, penalty and CoordinateScale-style Scaler fitted on the fit tools) is trained on the fit tools
            and scored on the validation (query) tools, with three feature sets:
              R  = the ridge control's usage_abs design (context, tau/100, 24 per-axis + 12 cross-axis descriptors)
              RT = R + causal trend features (wp09.trend)
              T  = trend features alone
            -> equal-tool MAE per set, beside the reference model's MAE on the same rows.
  residual  the reference model's inner out-of-fold errors (mean - y) are regressed on each feature set with
            leave-one-TOOL-out ridge (all occurrences of a tool held out together); MAE after subtracting the
            predicted error vs the model's MAE -> how much of the model's error each set explains.
Signals: residual explained by R (and high generalization ratio) -> encoding/learning problem; RT and T improving
the ridge and explaining residuals beyond R -> missing temporal information.

  python -B -m wp09.trend_probe [--reference notes/data/it005_reference_inner.json]
writes artifacts/wp09/score/trend_probe.json (called by wp09.diagnose when the reference extract exists).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from wp02.probes import Scaler, design
from .trend import NAMES, trend_features

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "notes/data/it005_reference_inner.json"
OUTPUT = ROOT / "artifacts/wp09/score/trend_probe.json"
PENALTY = 0.1  # as the registered ridge control (wp09/score.py baselines)
SETS = ("R", "RT", "T", "C", "RC")  # C = the last 6 trend values alone (cumulative usage + window bookkeeping)
SWEEP = (0.1, 1.0, 10.0, 100.0)  # RCA IT-006: penalty sensitivity (more inputs may need a stronger penalty)
assert NAMES[-6] == "log1p_readings"


def features(s):
    x, flags = design(s, "usage_abs", np.full((3, 8), np.nan))
    tr = trend_features(s.tau, s.absolute, s.force_hash != "")
    return {"R": (x, flags), "RT": (np.hstack((x, tr)), flags), "T": (tr, np.empty((len(tr), 0))),
            "C": (tr[:, -6:], np.empty((len(tr), 0))), "RC": (np.hstack((x, tr[:, -6:])), flags)}


def ridge_fit(blocks, targets, penalty=PENALTY):
    """Tool-balanced ridge (each tool weight 1/n_tools spread over its rows), Scaler fitted on these tools."""
    scaler = Scaler.fit([x for x, _ in blocks])
    X = np.vstack([scaler.apply(x, f) for x, f in blocks])
    w = np.concatenate([np.full(len(x), 1 / (len(blocks) * len(x))) for x, _ in blocks])
    y = np.concatenate(targets)
    xbar, ybar = w @ X, w @ y
    Xc = X - xbar
    coef = np.linalg.solve(Xc.T @ (w[:, None] * Xc) + penalty * np.eye(X.shape[1]), Xc.T @ (w * (y - ybar)))
    return lambda x, f: ybar + (scaler.apply(x, f) - xbar) @ coef


def equal_tool(per):
    return float(np.mean([np.mean(v) for v in per.values()])) if per else None


def run(reference=REFERENCE):
    ref = json.loads(Path(reference).read_text())
    ds = ref["dataset"]
    from .score import labels_for  # registered label reader (inner tools only are requested)
    tools = sorted({u for f in ref["fits"] for u in f["fit_scope"] + f["query_scope"]})
    y, _, series = labels_for(ds, tools)
    feats = {u: features(series[u]) for u in tools}
    rows = {u: [i for i, e in enumerate(series[u].ids) if str(e) in y] for u in tools}
    target = {u: np.array([y[str(series[u].ids[i])] for i in rows[u]]) / 100 for u in tools}

    # ridge test
    ridge = {k: defaultdict(list) for k in SETS + ("model", "elapsed_tau")}
    for f in ref["fits"]:
        for k in SETS:
            pred = ridge_fit([tuple(a[rows[u]] for a in feats[u][k]) for u in f["fit_scope"]],
                             [target[u] for u in f["fit_scope"]])
            for u in f["query_scope"]:
                p = np.maximum(0, pred(*(a[rows[u]] for a in feats[u][k])))
                ridge[k][u].append(float(np.mean(np.abs(p - target[u]) * 100)))
        for u, q in f["predictions"].items():
            m = {e: v for e, v in zip(q["events"], q["mean"])}
            ev = [str(series[u].ids[i]) for i in rows[u]]
            ridge["model"][u].append(float(np.mean([abs(m[e] - y[e]) for e in ev if e in m])))

    # residual test (leave-one-tool-out over the pooled out-of-fold occurrences)
    occ = []  # (tool, row indices into rows[u], residual/100, model mean/100)
    for f in ref["fits"]:
        for u, q in f["predictions"].items():
            m = {e: v for e, v in zip(q["events"], q["mean"])}
            idx = [j for j, i in enumerate(rows[u]) if str(series[u].ids[i]) in m]
            mean = np.array([m[str(series[u].ids[rows[u][j]])] for j in idx]) / 100
            occ.append((u, np.array(idx, dtype=int), mean - target[u][idx], mean))
    residual = {}
    base = defaultdict(list)
    for u, idx, r, mean in occ:
        base[u].append(float(np.mean(np.abs(r)) * 100))
    for k in SETS:
        per = defaultdict(list)
        for held in sorted({o[0] for o in occ}):
            train = [o for o in occ if o[0] != held]
            pred = ridge_fit([tuple(a[rows[o[0]]][o[1]] for a in feats[o[0]][k]) for o in train], [o[2] for o in train])
            for u, idx, r, mean in (o for o in occ if o[0] == held):
                corrected = mean - pred(*(a[rows[u]][idx] for a in feats[u][k]))
                per[u].append(float(np.mean(np.abs(corrected - target[u][idx])) * 100))
        residual[k] = equal_tool(per)
    sweep_ridge, sweep_residual = {}, {}
    for pen in SWEEP:
        per_set = {}
        for k in SETS:
            per = defaultdict(list)
            for f in ref["fits"]:
                pred = ridge_fit([tuple(a[rows[u]] for a in feats[u][k]) for u in f["fit_scope"]],
                                 [target[u] for u in f["fit_scope"]], pen)
                for u in f["query_scope"]:
                    p = np.maximum(0, pred(*(a[rows[u]] for a in feats[u][k])))
                    per[u].append(float(np.mean(np.abs(p - target[u]) * 100)))
            per_set[k] = equal_tool(per)
        sweep_ridge[str(pen)] = per_set
        per_set = {}
        for k in SETS:
            per = defaultdict(list)
            for held in sorted({o[0] for o in occ}):
                train = [o for o in occ if o[0] != held]
                pred = ridge_fit([tuple(a[rows[o[0]]][o[1]] for a in feats[o[0]][k]) for o in train],
                                 [o[2] for o in train], pen)
                for u, idx, r, mean in (o for o in occ if o[0] == held):
                    corrected = mean - pred(*(a[rows[u]][idx] for a in feats[u][k]))
                    per[u].append(float(np.mean(np.abs(corrected - target[u][idx])) * 100))
            per_set[k] = equal_tool(per)
        sweep_residual[str(pen)] = per_set
    out = dict(
        ridge_sweep_mae_s=sweep_ridge, residual_sweep_corrected_mae_s=sweep_residual,
        reference_run=ref["run"], dataset=ds, n_fits=len(ref["fits"]), n_features={k: int(feats[tools[0]][k][0].shape[1]) for k in SETS},
        ridge_mae_s={k: equal_tool(v) for k, v in ridge.items() if k != "elapsed_tau"},
        ridge_per_tool_s={k: {u: float(np.mean(v)) for u, v in ridge[k].items()} for k in SETS + ("model",)},
        residual_model_mae_s=equal_tool(base),
        residual_corrected_mae_s=residual,
        note="inner splits only; R = registered ridge design (usage_abs); T = wp09.trend features; C = cumulative subset",
    )
    return out


def main_from_diagnose(reference=REFERENCE):
    out = run(reference)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(out, indent=1))
    print("trend_probe:", json.dumps({k: out[k] for k in ("ridge_sweep_mae_s", "residual_model_mae_s", "residual_sweep_corrected_mae_s")}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=str(REFERENCE))
    a = ap.parse_args()
    out = run(a.reference)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("ridge_mae_s", "residual_model_mae_s", "residual_corrected_mae_s")}))


if __name__ == "__main__":
    main()
