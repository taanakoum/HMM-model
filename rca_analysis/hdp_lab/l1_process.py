"""L1: degradation process on MEASURED wear only (oracle observations, upper bound of FM-HDP).

Compares, under protocol v8 (leave-one-tool-out folds, inner rotations only):
  WI  Wiener random-drift process with conjugate updating (wp09.inspection, unchanged)
  GP  monotone gamma process, per-tool random-effect log-rate theta_u, power-law clock
      Lambda = (tau / 1000)^kappa, online particle filter over (W, theta) with Liu-West moves on theta,
      exact survival curve from the gamma CDF (no path simulation), RUL mean / median / 5-95 % quantiles.
Population fit of GP (training tools of the rotation only, raw readings before their endpoint):
  kappa: same grid and per-tool line rule as wp09.inspection.fit_prior;
  per tool: w = a + r Lambda  ->  theta_u = log r_u;  mu_theta, sigma_theta from the tools' log-rates
  (minus their estimation variance); xi^2 from increment variance net of reading noise:
  Var(dw) = xi^2 r dLambda + 2 s_obs^2  (method of moments, tool-balanced).
Release rule identical to wp09.inspection.forecast_tool: a pass's reading is used only at strictly later pass ends.

    python -B -m rca_analysis.hdp_lab.l1_process            # writes results/l1.json and prints the summary
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import gammainc

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wp02.data import CLOCK, Release  # noqa: E402
from wp09 import inspection as INS, paths  # noqa: E402,F401  (paths applies the v8 overlay: LOTO folds)

OUT = Path(__file__).resolve().parent / "results"
DS = "nonastreda"
N = 3000
STEP = 40.0  # survival grid, s
M = 400  # particles (weight-resampled) used for the exact survival curve
LW_A = 0.98  # Liu-West shrinkage


def lam(t, c):
    return (np.asarray(t, float) / INS.TREF) ** c


def fit_gp(series, s_obs, c):
    """series: {tool: (tau, raw wear)} training tools. Returns population parameters of the gamma process."""
    logr, varlogr, a0, xi2 = [], [], [], []
    for t, w in series.values():
        L = lam(t, c)
        coef, res = INS._line(L, w)
        r = max(coef[1], 1e-3)
        X = np.column_stack((np.ones_like(L), L))
        cov = np.linalg.inv(X.T @ X) * max(res.var(ddof=2), 1e-6)
        logr.append(np.log(r))
        varlogr.append(cov[1, 1] / r ** 2)
        a0.append(coef[0])
        dL, dw = np.diff(L), np.diff(w)
        ok = dL > 0
        xi2.append(max((np.mean(dw[ok] ** 2) - np.mean((r * dL[ok]) ** 2) - 2 * s_obs ** 2) / (r * np.mean(dL[ok])), 0.05))
    logr = np.array(logr)
    sig2 = max(logr.var(ddof=1) - np.mean(varlogr), 0.01 ** 2)
    return dict(c=c, mu=float(logr.mean()), sigma=float(np.sqrt(sig2)), xi2=float(np.median(xi2)),
                w0=float(np.mean(a0)), s0=float(max(np.std(a0, ddof=1), s_obs)), s_obs=s_obs)


def survival_summary(W, th, wt, tau, P, Wstar, horizon):
    """Exact RUL distribution of the particle mixture: P(T - tau <= t) = sum_i w_i P(W_i + G_i(t) >= W*)."""
    rng = np.random.default_rng(0)
    idx = np.searchsorted(np.cumsum(wt), (rng.random() + np.arange(M)) / M).clip(0, len(wt) - 1)
    W, th, wt = W[idx], th[idx], np.full(M, 1.0 / M)
    t = np.arange(0.0, horizon + STEP, STEP)
    dL = lam(tau + t, P["c"]) - lam(tau, P["c"])  # (G,)
    k = np.exp(th)[:, None] * dL[None, :] / P["xi2"]  # (N, G) gamma shapes
    gap = np.clip(Wstar - W, 0, None)[:, None] / P["xi2"]
    with np.errstate(invalid="ignore"):
        cdf_inc = np.where(gap > 0, 1.0 - gammainc(np.maximum(k, 1e-12), np.broadcast_to(gap, k.shape)), 1.0)
    cdf_inc[:, 0] = (gap[:, 0] <= 0).astype(float)
    F = np.clip(wt @ cdf_inc, 0, 1)
    F = np.maximum.accumulate(F)
    mean = float(np.sum(1.0 - F) * STEP)
    q = [float(np.interp(p, F, t, left=0.0, right=horizon)) for p in (0.05, 0.5, 0.95)]
    return mean, q


def forecast_gp(P, events, readings, Wstar, horizon, seed, n=N):
    rng = np.random.default_rng(seed)
    N_ = n
    W = np.maximum(rng.normal(P["w0"], P["s0"], N_), 0.0)
    th = rng.normal(P["mu"], P["sigma"], N_)
    wt = np.full(N_, 1.0 / N_)
    t_state = 0.0
    out, pending = [], {}

    def propagate(t_new):
        nonlocal W, t_state
        dL = lam(t_new, P["c"]) - lam(t_state, P["c"])
        if dL > 0:
            W = W + rng.gamma(np.exp(th) * dL / P["xi2"], P["xi2"])
        t_state = t_new

    for e in events:
        if e["kind"] == "pass_end":
            tau = float(e["tau_s"])
            propagate(max(tau, t_state))
            mean, (lo, med, hi) = survival_summary(W, th, wt, tau, P, Wstar, horizon)
            out.append((e["event_id"], tau, mean, med, lo, hi))
            if e["event_id"] in readings:
                pending[e["event_id"].split("/")[0]] = (tau, readings[e["event_id"]])
        else:
            got = pending.pop(e["event_id"].split("/")[0], None)
            if got is None:
                continue
            # the reading describes the tool at its pass end (<= current state time): score W there.
            # State time never runs ahead of the latest pass end here, so W is the state at got[0].
            ll = -0.5 * ((got[1] - W) / P["s_obs"]) ** 2
            wt = wt * np.exp(ll - ll.max())
            wt /= wt.sum()
            if 1.0 / np.sum(wt ** 2) < N_ / 2:  # systematic resampling + Liu-West move on theta
                idx = np.searchsorted(np.cumsum(wt), (rng.random() + np.arange(N_)) / N_).clip(0, N_ - 1)
                W, th = W[idx], th[idx]
                m, v = th.mean(), th.var()
                th = LW_A * th + (1 - LW_A) * m + rng.normal(0, np.sqrt((1 - LW_A ** 2) * v), N_)
                wt = np.full(N_, 1.0 / N_)
    return out


K_GRID = (1.0, 1.25, 1.5, 2.0, 2.5)
XI_GRID = (0.25, 1.0, 4.0, 16.0)  # um per unit Lambda (gamma volatility xi^2)


def interval_score(rows, y, alpha=0.1):
    lo, hi = np.array([x[4] for x in rows]), np.array([x[5] for x in rows])
    y = np.asarray(y, float)
    return float(np.mean((hi - lo) + 2 / alpha * np.clip(lo - y, 0, None) + 2 / alpha * np.clip(y - hi, 0, None)))


def select_hyper(series, s_obs, by_tool, readings, lab, Wstar, horizon, seed):
    """kappa and xi^2 by leave-one-TRAINING-tool-out 90 % interval score (training tools' own labels only;
    grid fixed above, chosen before any result)."""
    best = None
    for c in K_GRID:
        for xi2 in XI_GRID:
            sc = []
            for u in series:
                rest = {v: series[v] for v in series if v != u}
                P = dict(fit_gp(rest, s_obs, c), xi2=xi2)
                rows = [x for x in forecast_gp(P, by_tool[u], readings[u], Wstar, horizon, seed, n=600) if x[0] in lab]
                sc.append(interval_score(rows, [lab[x[0]] for x in rows]))
            if best is None or np.mean(sc) < best[0]:
                best = (float(np.mean(sc)), c, xi2)
    return best


S_GRID = np.round(np.arange(0.5, 6.001, 0.05), 2)  # interval widening factors around the median
F_EDGES = (1 / 3, 2 / 3)  # predicted life-fraction bins (label-free: tau / (tau + predicted mean RUL))
COV_TARGET = 0.90


def pred_third(rows):
    tau, mean = np.array([x[1] for x in rows], float), np.array([x[2] for x in rows], float)
    return np.digitize(tau / (tau + np.maximum(mean, 1.0)), F_EDGES)


def widen(rows, s_by_bin):
    """Scale each interval around its median by the factor of its predicted-third bin (lo clipped at 0)."""
    b = pred_third(rows)
    return [(e, t, m, md, max(0.0, md - s_by_bin[bb] * (md - lo)), md + s_by_bin[bb] * (hi - md))
            for (e, t, m, md, lo, hi), bb in zip(rows, b)]


def fit_third_scale(rows, y, tool=None, min_n=10):
    """Per predicted third: smallest factor with EQUAL-TOOL weighted coverage >= COV_TARGET on cross-fitted rows
    (rows weighted 1/n_tool, as the metric averages per tool; pooled factor when a bin has fewer than min_n rows)."""
    y = np.asarray(y, float)
    tool = np.zeros(len(y)) if tool is None else np.asarray(tool)
    _, inv, cnt = np.unique(tool, return_inverse=True, return_counts=True)
    wt = 1.0 / cnt[inv]
    md = np.array([x[3] for x in rows], float)
    lo, hi = np.array([x[4] for x in rows], float), np.array([x[5] for x in rows], float)
    b = pred_third(rows)

    def smallest(sel):
        for s in S_GRID:
            l, h = np.maximum(0, md[sel] - s * (md[sel] - lo[sel])), md[sel] + s * (hi[sel] - md[sel])
            if np.average((l <= y[sel]) & (y[sel] <= h), weights=wt[sel]) >= COV_TARGET:
                return float(s)
        return float(S_GRID[-1])

    pooled = smallest(np.ones(len(y), bool))
    return {bb: (smallest(b == bb) if (b == bb).sum() >= min_n else pooled) for bb in range(3)}


def loo_rows(series, s_obs, by_tool, readings, lab, Wstar, horizon, seed, c, xi2, n=1000):
    """Leave-one-training-tool-out forecasts at the selected (kappa, xi^2): fit tools' own labels only."""
    rows, y, tl = [], [], []
    for u in series:
        rest = {v: series[v] for v in series if v != u}
        P = dict(fit_gp(rest, s_obs, c), xi2=xi2)
        rr = [x for x in forecast_gp(P, by_tool[u], readings[u], Wstar, horizon, seed, n=n) if x[0] in lab]
        rows += rr
        y += [lab[x[0]] for x in rr]
        tl += [u] * len(rr)
    return rows, y, tl


def metrics(rows, y, life):
    ev, tau, mean, med, lo, hi = (np.array(x) for x in zip(*rows))
    y = np.asarray(y, float)
    el = np.maximum(life - tau, 0)
    frac = tau / (tau + y)
    res = dict(mae_mean=float(np.mean(np.abs(mean - y))), mae_median=float(np.mean(np.abs(med - y))),
               elapsed_mae=float(np.mean(np.abs(el - y))), cov90=float(np.mean((lo <= y) & (y <= hi))),
               bias=float(np.mean(mean - y)),
               jitter=float(np.mean(np.abs(np.diff(mean) + np.diff(tau)))) if len(tau) > 1 else 0.0)
    for b, name in enumerate(("early", "mid", "late")):
        s = (frac >= b / 3) & (frac < (b + 1) / 3)
        res[name] = (float(np.mean(np.abs(mean[s] - y[s]))), float(np.mean(np.abs(el[s] - y[s]))),
                     float(np.mean((lo[s] <= y[s]) & (y[s] <= hi[s])))) if s.any() else None
    return res


def run(reuse=False):
    """reuse: take (kappa, xi^2) per rotation from results/l1.json (skips the grid search), add the per-third
    calibrated arm GP3 and write results/l1c.json."""
    old = {(p['fold'], p['role']): p for p in json.loads((OUT / 'l1.json').read_text())['params']} if reuse else {}
    rel = Release()
    folds = rel.read(f"{DS}/folds.json")
    events = rel.read(f"{DS}/{CLOCK[DS]}/inputs.json")
    targets = rel.read(f"{DS}/{CLOCK[DS]}/targets.json")
    Wstar = INS.threshold(targets)
    readings = paths.wear_readings(DS)
    tails = {t["tool"]: t for t in targets["tails"]}
    lab = {r["event_id"]: r["rul_s"] for r in targets["landmarks"] if r["rul_valid"]}
    by_tool = {u: [e for e in events if e["tool"] == u] for u in tails}
    per = {"WI": {}, "GP": {}, "GP3": {}}
    params = []
    for k, fold in enumerate(folds):
        for r in range(4):
            predict = sorted(fold["inner"][r]["validation"])
            train = sorted(set(fold["train"]) - set(predict))
            series = {}
            for u in train:
                pts = [(e["tau_s"], readings[u][e["event_id"]]) for e in by_tool[u]
                       if e["kind"] == "pass_end" and e["event_id"] in readings[u] and e["tau_s"] <= tails[u]["endpoint_s"]]
                series[u] = (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
            life = float(np.mean([tails[u]["endpoint_s"] for u in train]))
            horizon = 2 * max(tails[u]["endpoint_s"] for u in train)
            prior = INS.fit_prior(series, horizon=horizon)
            if reuse:
                o = old[(k, f"inner{r}")]
                sc, c_sel, xi_sel = o['loo_interval_score'], o['c'], o['xi2']
            else:
                sc, c_sel, xi_sel = select_hyper(series, prior.s_obs, by_tool, readings, lab, Wstar, horizon, k * 10 + r)
            lr, ly, lt = loo_rows(series, prior.s_obs, by_tool, readings, lab, Wstar, horizon, k * 10 + r, c_sel, xi_sel)
            s3 = fit_third_scale(lr, ly, lt)
            P = dict(fit_gp(series, prior.s_obs, c_sel), xi2=xi_sel, loo_interval_score=sc)
            params.append(dict(fold=k, role=f"inner{r}", third_scale=[s3[0], s3[1], s3[2]], **P))
            print(f"fold {k} inner{r} third scales {s3}", flush=True)
            for u in predict:
                rows_wi = INS.forecast_tool(prior, by_tool[u], readings[u], Wstar, seed=k * 10 + r)
                rows_wi = [(e, t, m, m, lo, hi) for e, t, m, lo, hi in rows_wi]  # WI: median as point (as published)
                rows_gp = forecast_gp(P, by_tool[u], readings[u], Wstar, horizon, seed=k * 10 + r)
                for name, rows in (("WI", rows_wi), ("GP", rows_gp), ("GP3", widen(rows_gp, s3))):
                    keep = [x for x in rows if x[0] in lab]
                    per[name].setdefault(u, []).append(metrics(keep, [lab[x[0]] for x in keep], life))
    summary = {}
    for name, tools in per.items():
        pt = {u: {kk: float(np.mean([m[kk] for m in v])) for kk in ("mae_mean", "mae_median", "elapsed_mae", "cov90", "bias", "jitter")}
              for u, v in tools.items()}
        thirds = {}
        for nm in ("early", "mid", "late"):
            vals = [m[nm] for v in tools.values() for m in v if m[nm] is not None]
            thirds[nm] = dict(mae=float(np.mean([a for a, _, _ in vals])), elapsed=float(np.mean([b for _, b, _ in vals])),
                              cov90=float(np.mean([c for _, _, c in vals])))
        summary[name] = dict({kk: float(np.mean([p[kk] for p in pt.values()])) for kk in next(iter(pt.values()))},
                             thirds=thirds, per_tool=pt)
    OUT.mkdir(exist_ok=True)
    (OUT / ("l1c.json" if reuse else "l1.json")).write_text(json.dumps(dict(scope="inner out-of-fold, v8 LOTO folds, measured wear (oracle)",
                                                  summary=summary, params=params), indent=1))
    return summary


if __name__ == "__main__":
    s = run(reuse="--reuse" in sys.argv)
    for name, v in s.items():
        print(name, {k: round(x, 3) for k, x in v.items() if isinstance(x, float)})
        print("   thirds", {k: {a: round(b, 3) for a, b in d.items()} for k, d in v["thirds"].items()})
