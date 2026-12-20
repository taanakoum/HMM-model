"""L2b: label-free forecasts with RIDGE readouts (L2's MLP heads overfit: 50-81 um validation wear MAE vs 22.5 um for a
ridge readout in L3), a heavy-tailed (Student-t) tool-rate effect and per-predicted-third interval calibration.

Arms (all on the same LOTO inner rotations as L1/L2, same process (kappa, xi^2) per rotation from results/l1.json):
  ridge-{F,I,FI}       ridge readouts, Student-t theta (df 4)
  ridge-FI-normal      ablation: Gaussian theta
  mlp-FI               L2's MLP heads with Student-t theta (isolates the readout effect)
Each arm is reported raw and per-third calibrated ("+cal"). Calibration factors are fitted on leave-one-FIT-tool-out
forecasts: for each fit tool u the process (fit_gp), the readouts (cross-fitted) and the measurement model are all
refit without u, so no tool is forecast by a model that saw it. Validation tools' wear/labels are never read for fitting.

    python -B -m rca_analysis.hdp_lab.l2b_ridge [--workers 6]
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wp02.data import CLOCK, Release  # noqa: E402
from wp09 import inspection as INS, paths  # noqa: E402

from . import features as FE  # noqa: E402
from . import l1_process as L1  # noqa: E402
from .l1_process import DS, LW_A, OUT, lam, metrics, survival_summary  # noqa: E402
from .l2_heads import feats, monitor_of, train_head  # noqa: E402

ALPHAS = 10.0 ** np.arange(-1, 5.01, 0.5)
T_DF = 4
N_FC, N_LOO = 3000, 1000
ARMS = {"ridge-F": ("ridge", ("F",), "t"), "ridge-I": ("ridge", ("I",), "t"), "ridge-FI": ("ridge", ("F", "I"), "t"),
        "ridge-FI-normal": ("ridge", ("F", "I"), "normal"), "mlp-FI": ("mlp", ("F", "I"), "t")}


# ---------------------------------------------------------------- readouts
def train_ridge(X, w, fit, mon, seed=None):
    """Tool-balanced standardisation on fit tools; alpha by monitor-tool wear MAE; refit on fit tools only."""
    rows = {u: np.isfinite(X[u]).all(1) & np.isfinite(w[u]) for u in fit + [mon]}
    mu = np.mean([X[u][rows[u]].mean(0) for u in fit], 0)
    sd = np.sqrt(np.mean([X[u][rows[u]].var(0) + (X[u][rows[u]].mean(0) - mu) ** 2 for u in fit], 0)) + 1e-6
    Z = lambda a: (a - mu) / sd  # noqa: E731
    # tool-balanced weights so long tools do not dominate
    xs = np.concatenate([Z(X[u][rows[u]]) for u in fit])
    ys = np.concatenate([w[u][rows[u]] for u in fit])
    sw = np.concatenate([np.full(rows[u].sum(), 1.0 / rows[u].sum()) for u in fit])
    sw = sw / sw.mean()
    xm, ym = Z(X[mon][rows[mon]]), w[mon][rows[mon]]
    xbar, ybar = np.average(xs, 0, sw), np.average(ys, weights=sw)
    xc, yc = (xs - xbar) * np.sqrt(sw)[:, None], (ys - ybar) * np.sqrt(sw)
    U, S, Vt = np.linalg.svd(xc, full_matrices=False)
    uty = U.T @ yc

    def coef(a):
        return Vt.T @ (S / (S ** 2 + a) * uty)
    best = min(ALPHAS, key=lambda a: np.mean(np.abs((xm - xbar) @ coef(a) + ybar - ym)))
    beta = coef(best)
    mon_mae = float(np.mean(np.abs((xm - xbar) @ beta + ybar - ym)))

    def predict(x):
        out = np.full(len(x), np.nan)
        ok = np.isfinite(x).all(1)
        if ok.any():
            out[ok] = (Z(x[ok]) - xbar) @ beta + ybar
        return out
    return predict, mon_mae


TRAINERS = {"ridge": train_ridge, "mlp": train_head}


def oof_readouts(kind, X, w, fit, mon, seed):
    """Cross-fitted readouts of each fit tool (trained without it): {u: (n,) array}."""
    return {u: TRAINERS[kind](X, w, [v for v in fit if v != u], mon, seed)[0](X[u]) for u in fit}


def meas_from(oof, w, tools):
    """Measurement model r = a + b W + o_u + eps from OOF readouts of `tools` (Deming-free OLS; b floored)."""
    rh = np.concatenate([oof[u][np.isfinite(oof[u]) & np.isfinite(w[u])] for u in tools])
    ww = np.concatenate([w[u][np.isfinite(oof[u]) & np.isfinite(w[u])] for u in tools])
    tl = np.concatenate([[u] * int((np.isfinite(oof[u]) & np.isfinite(w[u])).sum()) for u in tools])
    b, a = np.polyfit(ww, rh, 1)
    b = max(b, 0.05)
    res = rh - a - b * ww
    means = np.array([res[tl == u].mean() for u in tools])
    within = np.mean([res[tl == u].var(ddof=1) for u in tools])
    n_avg = np.mean([np.sum(tl == u) for u in tools])
    tau2 = max(means.var(ddof=1) - within / n_avg, 1.0)
    return dict(a=float(a), b=float(b), sigma=float(np.sqrt(within)), tau=float(np.sqrt(tau2)))


# ---------------------------------------------------------------- filter
def forecast(P, events, obs, meas, Wstar, horizon, seed, n, theta="t"):
    rng = np.random.default_rng(seed)
    W = np.maximum(rng.normal(P["w0"], P["s0"], n), 0.0)
    z = rng.standard_t(T_DF, n) if theta == "t" else rng.normal(0, 1, n)
    th = P["mu"] + P["sigma"] * z
    off = {m: rng.normal(0, meas[m]["tau"], n) for m in meas}
    wt = np.full(n, 1.0 / n)
    t_state, out, pending = 0.0, [], {}

    def update(m, r):
        nonlocal wt, W, th, off
        c = meas[m]
        ll = -0.5 * ((r - c["a"] - c["b"] * W - off[m]) / c["sigma"]) ** 2
        wt = wt * np.exp(ll - ll.max())
        wt /= wt.sum()
        if 1.0 / np.sum(wt ** 2) < n / 2:
            idx = np.searchsorted(np.cumsum(wt), (rng.random() + np.arange(n)) / n).clip(0, n - 1)
            W, th = W[idx], th[idx]
            off = {k: v[idx] for k, v in off.items()}
            for name in ["th"] + list(off):
                v = th if name == "th" else off[name]
                mv, vv = v.mean(), v.var()
                nv = LW_A * v + (1 - LW_A) * mv + rng.normal(0, np.sqrt((1 - LW_A ** 2) * vv), n)
                if name == "th":
                    th = nv
                else:
                    off[name] = nv
            wt = np.full(n, 1.0 / n)

    for e in events:
        if e["kind"] == "pass_end":
            tau = float(e["tau_s"])
            dL = lam(tau, P["c"]) - lam(t_state, P["c"])
            if dL > 0:
                W = W + rng.gamma(np.exp(th) * dL / P["xi2"], P["xi2"])
            t_state = max(tau, t_state)
            if "F" in meas and e["event_id"] in obs["F"] and np.isfinite(obs["F"][e["event_id"]]):
                update("F", obs["F"][e["event_id"]])
            mean, (lo, med, hi) = survival_summary(W, th, wt, tau, P, Wstar, horizon)
            out.append((e["event_id"], tau, mean, med, lo, hi))
            pending[e["event_id"].split("/")[0]] = e["event_id"]
        else:
            eid = pending.pop(e["event_id"].split("/")[0], None)
            if eid and "I" in meas and eid in obs["I"] and np.isfinite(obs["I"][eid]):
                update("I", obs["I"][eid])
    return out


# ---------------------------------------------------------------- one rotation (worker)
_G = {}


def _init():
    import torch
    torch.set_num_threads(1)
    rel = Release()
    G = _G
    G["folds"] = rel.read(f"{DS}/folds.json")
    G["events"] = rel.read(f"{DS}/{CLOCK[DS]}/inputs.json")
    targets = rel.read(f"{DS}/{CLOCK[DS]}/targets.json")
    G["Wstar"] = INS.threshold(targets)
    G["tails"] = {t["tool"]: t for t in targets["tails"]}
    G["lab"] = {r["event_id"]: r["rul_s"] for r in targets["landmarks"] if r["rul_valid"]}
    G["readings"] = paths.wear_readings(DS)
    data, dino = FE.load_all()
    G["data"], G["X"] = data, feats(data, dino)
    G["wear"] = {u: np.array([G["readings"][u].get(str(e), np.nan) for e in data[u].ids]) for u in data}
    G["ids"] = {u: [str(e) for e in data[u].ids] for u in data}
    G["by_tool"] = {u: [e for e in G["events"] if e["tool"] == u] for u in data}
    G["l1"] = {(p["fold"], p["role"]): p for p in json.loads((OUT / "l1.json").read_text())["params"]}


def _series(u):
    G = _G
    pts = [(e["tau_s"], G["readings"][u][e["event_id"]]) for e in G["by_tool"][u]
           if e["kind"] == "pass_end" and e["event_id"] in G["readings"][u] and e["tau_s"] <= G["tails"][u]["endpoint_s"]]
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def rotation(k, r):
    G = _G
    fold = G["folds"][k]
    val = fold["inner"][r]["validation"][0]
    rest = sorted(set(fold["train"]) - {val})
    mon = monitor_of(k, r, rest)
    fit = [u for u in rest if u != mon]
    p1 = G["l1"][(k, f"inner{r}")]
    seed = k * 10 + r
    tails, lab, data = G["tails"], G["lab"], G["data"]
    w_fit = {u: np.where(data[u].tau <= tails[u]["endpoint_s"], G["wear"][u], np.nan) for u in rest}
    life = float(np.mean([tails[u]["endpoint_s"] for u in rest]))
    horizon = 2 * max(tails[u]["endpoint_s"] for u in rest)
    series = {u: _series(u) for u in rest}
    P = dict(L1.fit_gp(series, p1["s_obs"], p1["c"]), xi2=p1["xi2"])

    # readouts per kind and modality: validation readout (trained on all fit tools) + OOF readouts of fit tools
    kinds = sorted({a[0] for a in ARMS.values()})
    val_obs, oof, wear_mae = {}, {}, {}
    for kind in kinds:
        for m in ("F", "I"):
            pred, _ = TRAINERS[kind](G["X"][m], w_fit, fit, mon, seed)
            val_obs[(kind, m)] = pred(G["X"][m][val])
            oof[(kind, m)] = oof_readouts(kind, G["X"][m], w_fit, fit, mon, seed)
            mm = meas_from(oof[(kind, m)], w_fit, fit)
            rv, wv = val_obs[(kind, m)], G["wear"][val]
            ok = np.isfinite(rv) & np.isfinite(wv)
            wear_mae[f"{kind}-{m}"] = float(np.mean(np.abs((rv[ok] - mm["a"]) / mm["b"] - wv[ok])))

    out = {}
    for arm, (kind, mods, theta) in ARMS.items():
        meas = {m: meas_from(oof[(kind, m)], w_fit, fit) for m in mods}
        obs = {m: dict(zip(G["ids"][val], val_obs[(kind, m)])) for m in mods}
        rows = forecast(P, G["by_tool"][val], obs, meas, G["Wstar"], horizon, seed, N_FC, theta)
        keep = [x for x in rows if x[0] in lab]
        # leave-one-fit-tool-out forecasts for the per-third factors (process, readouts, measurement refit without u)
        lr, ly, lt = [], [], []
        for u in fit:
            others = [v for v in fit if v != u]
            Pu = dict(L1.fit_gp({v: series[v] for v in rest if v != u}, p1["s_obs"], p1["c"]), xi2=p1["xi2"])
            # OOF readouts of u (trained without u) are exactly oof[...][u]; measurement model refit without u
            meas_u = {m: meas_from(oof[(kind, m)], w_fit, others) for m in mods}
            obs_u = {m: dict(zip(G["ids"][u], oof[(kind, m)][u])) for m in mods}
            ru = [x for x in forecast(Pu, G["by_tool"][u], obs_u, meas_u, G["Wstar"], horizon, seed, N_LOO, theta)
                  if x[0] in lab]
            lr += ru
            ly += [lab[x[0]] for x in ru]
            lt += [u] * len(ru)
        s3 = L1.fit_third_scale(lr, ly, lt)
        cal = [x for x in L1.widen(rows, s3) if x[0] in lab]
        y = [lab[x[0]] for x in keep]
        out[arm] = metrics(keep, y, life)
        out[arm + "+cal"] = metrics(cal, y, life)
        out[arm + "+cal"]["third_scale"] = [s3[0], s3[1], s3[2]]
    return dict(fold=k, role=f"inner{r}", val=val, monitor=mon, wear_mae=wear_mae, arms=out)


def run(workers):
    rel = Release()
    folds = rel.read(f"{DS}/folds.json")
    jobs = [(k, r) for k in range(len(folds)) for r in range(4)]
    res = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex:
        futs = [ex.submit(rotation, k, r) for k, r in jobs]
        for f in futs:
            x = f.result()
            res.append(x)
            print(f"fold {x['fold']} {x['role']} val {x['val']}: wear MAE "
                  + " ".join(f"{a} {b:.1f}" for a, b in x["wear_mae"].items())
                  + " | ridge-FI+cal " + f"{x['arms']['ridge-FI+cal']['mae_mean']:.0f}s", flush=True)
    summary = {}
    for arm in res[0]["arms"]:
        per = {}
        for x in res:
            per.setdefault(x["val"], []).append(x["arms"][arm])
        pt = {u: {kk: float(np.mean([m[kk] for m in v])) for kk in ("mae_mean", "mae_median", "elapsed_mae", "cov90", "bias", "jitter")}
              for u, v in per.items()}
        thirds = {}
        for nm in ("early", "mid", "late"):
            vals = [m[nm] for v in per.values() for m in v if m[nm] is not None]
            thirds[nm] = dict(mae=float(np.mean([a for a, _, _ in vals])), elapsed=float(np.mean([b for _, b, _ in vals])),
                              cov90=float(np.mean([c for _, _, c in vals])))
        summary[arm] = dict({kk: float(np.mean([p[kk] for p in pt.values()])) for kk in next(iter(pt.values()))},
                            thirds=thirds, per_tool=pt)
    wear = {k: float(np.mean([x["wear_mae"][k] for x in res])) for k in res[0]["wear_mae"]}
    (OUT / "l2b.json").write_text(json.dumps(dict(scope="inner out-of-fold, v8 LOTO folds, label-free readouts",
                                                   summary=summary, val_wear_mae=wear, rotations=res), indent=1))
    return summary, wear


if __name__ == "__main__":
    nw = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else min(6, os.cpu_count() or 1)
    s, wm = run(nw)
    print("validation wear MAE (um):", {k: round(v, 1) for k, v in wm.items()})
    for name, v in s.items():
        print(f"{name:20s}", {k: round(x, 3) for k, x in v.items() if isinstance(x, float)})
        print("   thirds", {k: {a: round(b, 3) for a, b in d.items()} for k, d in v["thirds"].items()})
