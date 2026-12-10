"""Load the baseline run's per-event forecasts (inner out-of-fold and outer test) for documentation and post-hoc study.

Inner OOF: fold k, inner fit r predicts its held-out inner tools; the union over r = 0..3 covers all 8 outer-training
tools of fold k. Outer test: the fold's refit predicts its 2 outer-test tools (read only inside a milestone).
Elapsed-life control of a fit: max(0, L - tau) with L = that fit's life_s (mean endpoint of its fit tools), exactly the
control of wp09/score.py:baselines for the outer refit.
"""

import json
import os
from pathlib import Path

import numpy as np

RUN = Path("/gpfs/workdir/alakoummo/p14-rca/runs/IT-000-full-62330da-1208-074802")
ART = RUN / "artifacts/wp09"
RUNS = RUN.parent
# Optional per-(arm, fold) run sources for arms trained in other runs: env P14_FIT_SOURCES = JSON
# {"arm": {"fold": "run_id", "fold/refit": "run_id", ...}}; "k/refit" (optional) names the run of fold k's refit when
# it was trained apart from the inner fits; anything not listed comes from the baseline run.
SOURCES = json.loads(os.environ.get("P14_FIT_SOURCES", "{}"))
# Optional fold restriction (env P14_FOLDS="0,1,2,3"): a common subset when one arm's fold is not trained yet
FOLDS = [int(k) for k in os.environ.get("P14_FOLDS", "0,1,2,3,4").split(",")]
ARMS = ("A0", "A1", "A1r", "A1rw", "A2")
NATURAL = "feed/natural"
NEAR_END_S = 600.0
KEYS = ("tau_s", "y", "mean", "passage", "lo", "median", "hi")


def fit_path(k, arm, role):
    s = SOURCES.get(arm, {})
    src = s.get(f"{k}/{role}", s.get(str(k)))
    art = RUNS / src / "artifacts/wp09" if src else ART
    return art / f"fits/nonastreda/fold{k}/{arm}/seed0/{role}.json"


def _tool(pred, life):
    a = {key: np.asarray(pred[key], float) for key in KEYS}
    order = np.argsort(a["tau_s"], kind="stable")
    a = {key: v[order] for key, v in a.items()}
    a["realized"] = [pred["realized"][i] for i in order]
    a["elapsed"] = np.maximum(0.0, life - a["tau_s"])
    a["life_fit"] = life
    ok = np.isfinite(a["y"])
    return {key: (v[ok] if isinstance(v, np.ndarray) else ([x for x, o in zip(v, ok) if o] if isinstance(v, list)
                                                            else v)) for key, v in a.items()}


def load(arm, role_kind, views=(NATURAL,)):
    """{fold: {tool: {view: arrays}}}; role_kind 'inner' (OOF over r=0..3) or 'outer' (refit).
    arm 'ENS:A+B[+C]' = equal-weight average of the members' mean/median/lo/hi/passage on identical events."""
    if arm.startswith("ENS:"):
        members = [load(m, role_kind, views) for m in arm[4:].split("+")]
        out = {}
        for k, tools in members[0].items():
            out[k] = {}
            for u, vs in tools.items():
                out[k][u] = {}
                for v, a in vs.items():
                    parts = [m[k][u][v] for m in members if u in m[k] and v in m[k][u]]
                    if len(parts) != len(members):
                        continue
                    for b in parts[1:]:
                        if not np.allclose(b["tau_s"], a["tau_s"]) or not np.allclose(b["y"], a["y"]):
                            raise ValueError(f"{arm}: members not aligned for fold {k} {u} {v}")
                    e = dict(a)
                    for key in ("mean", "median", "lo", "hi", "passage"):
                        e[key] = np.mean([b[key] for b in parts], 0)
                    out[k][u][v] = e
        return out
    out = {}
    for k in FOLDS:
        out[k] = {}
        roles = [f"inner{r}" for r in range(4)] if role_kind == "inner" else ["refit"]
        for role in roles:
            f = fit_path(k, arm, role)
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            for u in r["query_scope"]:
                if u not in r["predictions"]:
                    continue
                out[k][u] = {v: _tool(r["predictions"][u][v], r["life_s"]) for v in
                             (r["predictions"][u] if views is None else views) if v in r["predictions"][u]}
    return out


def fit_meta(k, arm, role="refit"):
    """ENS arms: the first member's metadata (scopes are identical; internals then describe that member)."""
    if arm.startswith("ENS:"):
        arm = arm[4:].split("+")[0]
    return json.loads(fit_path(k, arm, role).read_text())


def arm_dir(arm):
    """Folder name of an arm under docs/final ('ENS:A1rw+A1rwC' -> 'ENS_A1rw_A1rwC')."""
    return arm.replace("ENS:", "ENS_").replace("+", "_")


def metrics(a, scale=1.0, mean=None):
    """Per-tool point and interval metrics (score.py definitions plus MAPE family and quantile reliability)."""
    y = a["y"]
    m = a["mean"] if mean is None else mean
    e = m - y
    endpoint = float(np.median(y + a["tau_s"]))
    c = np.log(a["median"])
    lo_c = np.exp(c - scale * (c - np.log(a["lo"])))
    hi_c = np.exp(c + scale * (np.log(a["hi"]) - c))
    far = y > NEAR_END_S
    near = y <= NEAR_END_S
    alpha = 0.10
    return dict(
        n=int(len(y)), mae_s=float(np.mean(abs(e))), rmse_s=float(np.sqrt(np.mean(e ** 2))),
        medae_s=float(np.median(abs(e))), bias_s=float(np.mean(e)),
        mape_far_pct=float(100 * np.mean(abs(e[far]) / y[far])) if far.any() else None,
        smape_pct=float(100 * np.mean(2 * abs(e) / np.maximum(abs(m) + abs(y), 1e-9))),
        wape_pct=float(100 * np.sum(abs(e)) / max(np.sum(y), 1e-9)),
        nmae_life_pct=float(100 * np.mean(abs(e)) / endpoint),
        near_end_mae_s=float(np.mean(abs(e[near]))) if near.any() else None,
        passage_mae_s=float(np.mean(abs(a["passage"] - y))),
        elapsed_mae_s=float(np.mean(abs(a["elapsed"] - y))),
        coverage90=float(np.mean((y >= a["lo"]) & (y <= a["hi"]))),
        coverage90_cal=float(np.mean((y >= lo_c) & (y <= hi_c))),
        below_lo=float(np.mean(y < a["lo"])), below_median=float(np.mean(y < a["median"])),
        above_hi=float(np.mean(y > a["hi"])),
        width_s=float(np.mean(a["hi"] - a["lo"])), width_cal_s=float(np.mean(hi_c - lo_c)),
        interval_score_s=float(np.mean((a["hi"] - a["lo"]) + 2 / alpha * np.maximum(a["lo"] - y, 0)
                                       + 2 / alpha * np.maximum(y - a["hi"], 0))),
        endpoint_s=endpoint,
    )


def equal_tool(per_tool):
    """Equal-tool mean of each metric over tools (None-safe)."""
    keys = per_tool[next(iter(per_tool))].keys()
    out = {}
    for key in keys:
        vals = [d[key] for d in per_tool.values() if d.get(key) is not None]
        out[key] = float(np.mean(vals)) if vals else None
    out["tools"] = len(per_tool)
    return out


def boot_ci(diffs, n=10000, seed=0):
    d = np.asarray(diffs, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)
