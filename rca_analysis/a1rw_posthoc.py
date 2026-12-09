"""CPU-only post-hoc corrections of the baseline A1rw forecasts (no retraining, no GPU).

Protocol (no selection by the outer test):
  * For outer fold k every correction's parameters are fitted on fold k's inner out-of-fold forecasts only
    (8 outer-training tools, natural feed view, equal-tool MAE objective, grid search).
  * The method is chosen by a nested leave-one-tool-out (LOTO) estimate inside the inner OOF: parameters fitted on 7
    tools, error measured on the 8th, averaged over tools and folds. The outer test is then read once to confirm.
  * Every correction is causal: the forecast at event t uses only events <= t of the same tool, the fit's own
    life_s (mean endpoint of its training tools) and the model's own forecasts. No true lifetime enters.
  * Interval recalibration for a corrected forecast is fitted on inner OOF (LOTO corrected forecasts) and assessed on
    the outer test, i.e. calibration data are separate from the assessment data.
Derivations: docs/a1rw/POSTHOC_OPTIMIZATION.md. Output: docs/a1rw/posthoc.json (+ per-event corrected forecasts).
"""

import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rca_analysis.a1rw_data import FOLDS, NATURAL, boot_ci, load  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / os.environ.get("REPORT_OUT", "docs/a1rw")
ARM = os.environ.get("REPORT_ARM", "A1rw")
Z90 = 1.6448536269514722


# ------------------------------------------------------------------ vectorised causal filters (params: G x k)
def f_raw(a, P):
    return a["mean"][None, :].repeat(len(P), 0), None


def f_affine(a, P):
    return np.maximum(0, P[:, :1] * a["mean"][None] + P[:, 1:2]), None


def f_blend(a, P):
    w = P[:, :1]
    return w * a["mean"][None] + (1 - w) * a["elapsed"][None], None


def f_alpha(a, P):
    """M3: constant-gain filter on the RUL clock, started at the first forecast."""
    al = P[:, 0]
    z, tau = a["mean"], a["tau_s"]
    s = np.empty((len(P), len(z)))
    s[:, 0] = z[0]
    for t in range(1, len(z)):
        prior = np.maximum(0.0, s[:, t - 1] - (tau[t] - tau[t - 1]))
        s[:, t] = prior + al * (z[t] - prior)
    return s, None


def f_alpha_warm(a, P):
    """M9: M3 with a diffuse start: gain_t = max(alpha, 1/(t+1)), i.e. the running mean of the clock-shifted
    forecasts until it reaches the steady constant gain (Kalman filter with an infinite-variance prior)."""
    al = P[:, 0]
    z, tau = a["mean"], a["tau_s"]
    s = np.empty((len(P), len(z)))
    s[:, 0] = z[0]
    for t in range(1, len(z)):
        prior = np.maximum(0.0, s[:, t - 1] - (tau[t] - tau[t - 1]))
        s[:, t] = prior + np.maximum(al, 1.0 / (t + 1)) * (z[t] - prior)
    return s, None


def _kalman(a, q, p0, R):
    """Scalar Kalman filter, state x = RUL (s): x_t = x_{t-1} - dtau + w, w ~ N(0, q dtau/100);
    z_t = x_t + v, v ~ N(0, R_t); prior x_0 ~ N(max(0, L - tau_0), p0) with L = the fit's life_s."""
    z, tau = a["mean"], a["tau_s"]
    G, n = len(q), len(z)
    x = np.empty((G, n))
    var = np.empty((G, n))
    m = np.full(G, max(0.0, a["life_fit"] - tau[0]))
    p = p0.copy()
    for t in range(n):
        if t:
            dt = tau[t] - tau[t - 1]
            m = np.maximum(0.0, x[:, t - 1] - dt)
            p = var[:, t - 1] + q * dt / 100
        r = R[:, t] if R.ndim == 2 else R
        k = p / (p + r)
        x[:, t] = m + k * (z[t] - m)
        var[:, t] = (1 - k) * p
    return np.maximum(0.0, x), var


def f_kalman(a, P):
    """M7: homoscedastic Kalman with the fleet-life prior; params (q, p0) in s^2 units, R = 1e6 s^2 (1000 s)^2."""
    return _kalman(a, P[:, 0], P[:, 1], np.full(len(P), 1e6))


def f_kalman_het(a, P):
    """M8: Kalman whose measurement variance is the model's own predictive variance, scaled:
    R_t = (c * sigma_t)^2, sigma_t = (hi_t - lo_t) / (2 * 1.645) (q05..q95 width); params (q, p0, c)."""
    sig = (a["hi"] - a["lo"]) / (2 * Z90)
    R = (P[:, 2:3] * sig[None]) ** 2
    return _kalman(a, P[:, 0], P[:, 1], R)


LOG = lambda lo, hi, n: np.round(np.logspace(lo, hi, n), 6)  # noqa: E731
def f_alpha_stretch(a, P):
    """M10: M3 then a two-sided stretch about a pivot, x' = max(0, p + s (x - p)), s >= 1. Targets the compression
    of the forecasts toward mid-life RUL (too low early, too high late). Params (alpha, s, p)."""
    x, _ = f_alpha(a, P[:, :1])
    return np.maximum(0.0, P[:, 2:3] + P[:, 1:2] * (x - P[:, 2:3])), None


def f_alpha_late(a, P):
    """M11: M3 then a one-sided late shrink, x' = max(0, x - beta * max(0, h - x)): only short forecasts are lowered
    (late-life optimism), long ones are untouched. Params (alpha, beta, h)."""
    x, _ = f_alpha(a, P[:, :1])
    return np.maximum(0.0, x - P[:, 1:2] * np.maximum(0.0, P[:, 2:3] - x)), None


METHODS = {
    "M0 raw": (f_raw, np.zeros((1, 1))),
    "M1 affine a*m+b": (f_affine, np.array(list(itertools.product(np.arange(0.5, 1.3001, 0.05),
                                                                  np.arange(-600, 601, 50.0))))),
    "M2 blend with elapsed life": (f_blend, np.arange(0, 1.0001, 0.05)[:, None]),
    "M3 constant-gain RUL-clock filter": (f_alpha, np.arange(0.05, 1.0001, 0.05)[:, None]),
    "M9 RUL-clock filter, diffuse start": (f_alpha_warm, np.arange(0.05, 1.0001, 0.05)[:, None]),
    "M10 RUL-clock filter + stretch about a pivot": (f_alpha_stretch, np.array(list(itertools.product(
        np.arange(0.05, 0.5001, 0.05), np.arange(1.0, 1.6001, 0.05), np.arange(600, 2401, 200.0))))),
    "M11 RUL-clock filter + late shrink": (f_alpha_late, np.array(list(itertools.product(
        np.arange(0.05, 0.5001, 0.05), np.arange(0.0, 1.0001, 0.05), np.arange(300, 1801, 150.0))))),
    "M7 Kalman, fleet-life prior": (f_kalman, np.array(list(itertools.product(LOG(2, 7, 16), LOG(4, 8, 13))))),
    "M8 Kalman, fleet prior + model uncertainty": (
        f_kalman_het, np.array(list(itertools.product(LOG(2, 7, 11), LOG(4, 8, 9), LOG(-1, 1, 9))))),
}


def tool_errors(tools, f, P):
    """{tool: mean |err| per grid point (G,)}"""
    return {u: np.mean(abs(f(a, P)[0] - a["y"][None]), 1) for u, a in tools.items()}


def best(errs, keys):
    m = np.mean([errs[u] for u in keys], 0)
    i = int(np.argmin(m))
    return i, float(m[i])


def interval(a, x, var, f_name, raw):
    """Central 90% interval of a corrected forecast before recalibration (scale s=1)."""
    if var is not None:
        sd = np.sqrt(var)
        return x - Z90 * sd, x + Z90 * sd
    ratio = np.where(raw["mean"] > 0, x / raw["mean"], 1.0)  # move the model's quantiles with the point
    return raw["lo"] * ratio, raw["hi"] * ratio


def scaled(lo, hi, x, s):
    return x - s * (x - lo), x + s * (hi - x)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inner = load(ARM, "inner")
    # INNER_ONLY=1: never open outer-test (refit) files; outer fields are left empty (integrity guard, no milestone)
    outer = {k: {} for k in FOLDS} if os.environ.get("INNER_ONLY") else load(ARM, "outer", views=None)
    res = {"protocol": __doc__.strip().splitlines()[2:13], "methods": {}}
    corrected = {}
    for name, (f, P) in METHODS.items():
        loto, params, outer_tool, view_mae = [], {}, {}, {}
        inner_pred, outer_pred = {}, {}
        for k in FOLDS:
            tools = {u: d[NATURAL] for u, d in inner[k].items()}
            errs = tool_errors(tools, f, P)
            for u in tools:
                i, _ = best(errs, [x for x in tools if x != u])
                loto.append(float(errs[u][i]))
                x, var = f(tools[u], P[i:i + 1])
                lo, hi = interval(tools[u], x[0], None if var is None else var[0], name, tools[u])
                inner_pred[(k, u)] = dict(x=x[0], lo=lo, hi=hi)
            i, _ = best(errs, list(tools))
            params[k] = P[i].tolist()
            for u, d in outer[k].items():
                for v, av in d.items():
                    x, var = f(av, P[i:i + 1])
                    view_mae.setdefault(v, {})[u] = float(np.mean(abs(x[0] - av["y"])))
                    if v == NATURAL:
                        lo, hi = interval(av, x[0], None if var is None else var[0], name, av)
                        outer_pred[(k, u)] = dict(x=x[0], lo=lo, hi=hi)
                        outer_tool[u] = (view_mae[v][u], float(np.mean(abs(av["elapsed"] - av["y"]))),
                                         float(np.mean(abs(av["mean"] - av["y"]))))
        # conformal interval scale per outer fold, fitted on that fold's inner LOTO-corrected forecasts
        scales = {}
        for k in FOLDS:
            units = [(kk, u) for (kk, u) in inner_pred if kk == k]
            for s in np.round(np.arange(0.3, 6.001, 0.02), 2):
                cov = np.mean([np.mean((inner[k][u][NATURAL]["y"] >= scaled(inner_pred[(k, u)]["lo"],
                               inner_pred[(k, u)]["hi"], inner_pred[(k, u)]["x"], s)[0]) &
                               (inner[k][u][NATURAL]["y"] <= scaled(inner_pred[(k, u)]["lo"],
                               inner_pred[(k, u)]["hi"], inner_pred[(k, u)]["x"], s)[1])) for (_, u) in units])
                if cov >= 0.90:
                    break
            scales[k] = float(s)
        for (k, u), p in outer_pred.items():
            p["lo_cal"], p["hi_cal"] = scaled(p["lo"], p["hi"], p["x"], scales[k])
        for (k, u), p in inner_pred.items():
            p["lo_cal"], p["hi_cal"] = scaled(p["lo"], p["hi"], p["x"], scales[k])
        corrected[name] = dict(inner=inner_pred, outer=outer_pred, scales=scales)
        tools_sorted = sorted(outer_tool)
        diffs = [outer_tool[u][0] - outer_tool[u][1] for u in tools_sorted]
        gain = [outer_tool[u][0] - outer_tool[u][2] for u in tools_sorted]
        outage = {v: float(np.mean(list(d.values()))) for v, d in view_mae.items() if "/natural" not in v}
        inner_loto = float(np.mean([np.mean([e for e, (kk, u) in zip(loto, inner_pred) if u == t])
                                    for t in {u for _, u in inner_pred}]))
        if not outer_tool:
            res["methods"][name] = dict(params_by_fold=params, interval_scale_by_fold=scales, inner_loto_mae_s=inner_loto)
            print(f"{name:44s} LOTO {inner_loto:5.0f}  (inner only)  scale {scales}")
            continue
        rec = dict(params_by_fold=params, interval_scale_by_fold=scales,
                   inner_loto_mae_s=inner_loto,
                   outer_mae_s=float(np.mean([outer_tool[u][0] for u in tools_sorted])),
                   outer_vs_elapsed=dict(zip(("mean_s", "ci95_lo", "ci95_hi"), boot_ci(diffs)),
                                         improved=int(sum(x < 0 for x in diffs)), tools=len(diffs)),
                   outer_vs_raw=dict(zip(("mean_s", "ci95_lo", "ci95_hi"), boot_ci(gain)),
                                     improved=int(sum(x < 0 for x in gain))),
                   outer_outage_mean_mae_s=float(np.mean(list(outage.values()))),
                   outer_outage_worst=max(outage.items(), key=lambda kv: kv[1]),
                   outer_view_mae_s=outage)
        res["methods"][name] = rec
        print(f"{name:44s} LOTO {rec['inner_loto_mae_s']:5.0f}  outer {rec['outer_mae_s']:5.0f}  "
              f"vs elapsed {rec['outer_vs_elapsed']['mean_s']:+5.0f} [{rec['outer_vs_elapsed']['ci95_lo']:+.0f},"
              f"{rec['outer_vs_elapsed']['ci95_hi']:+.0f}] {rec['outer_vs_elapsed']['improved']}/10  "
              f"outage mean {rec['outer_outage_mean_mae_s']:.0f}  scale {scales}")
    # sensitivity: one global alpha for every fold (no fitting), inner (all OOF tools) and outer MAE
    sens = {}
    grid = np.round(np.arange(0.02, 1.0001, 0.02), 2)
    for name, f in (("M3", f_alpha), ("M9", f_alpha_warm)):
        rows = []
        for part, data in (("inner", inner), ("outer", outer)):
            per_tool = {}
            for k in FOLDS:
                for u, d in data[k].items():
                    a = d[NATURAL]
                    per_tool.setdefault(u, []).append(np.mean(abs(f(a, grid[:, None])[0] - a["y"][None]), 1))
            rows.append(np.mean([np.mean(v, 0) for v in per_tool.values()], 0) if per_tool else None)
        sens[name] = dict(alpha=grid.tolist(), inner_mae_s=rows[0].tolist(),
                          outer_mae_s=None if rows[1] is None else rows[1].tolist())
    res["alpha_sensitivity"] = sens
    chosen = min(res["methods"], key=lambda n: res["methods"][n]["inner_loto_mae_s"])
    res["chosen_by_inner_loto"] = chosen
    print("chosen by inner LOTO:", chosen)
    (OUT / "posthoc.json").write_text(json.dumps(res, indent=1, default=float))
    ser = {name: {part: {f"{k}|{u}": {kk: np.asarray(v).tolist() for kk, v in p.items()}
                         for (k, u), p in c[part].items()} for part in ("inner", "outer")}
           for name, c in corrected.items()}
    (OUT / "posthoc_forecasts.json").write_text(json.dumps(ser))


if __name__ == "__main__":
    main()
