"""L5: the degradation-process layer on top of A1rwWF (the adopted v8 model): A1rwWF's inner out-of-fold RUL forecast
is treated as an OBSERVATION of the latent wear state, fused with the gamma process (and optionally a ridge photo
readout), giving a filtered RUL with native intervals.

Source: docs/v8/A1rwWF/posthoc_forecasts.json, "M0 raw" (A1rwWF natural-view mean RUL) and "M3 constant-gain RUL-clock
filter" (the post-hoc bar), INNER keys only ('k|tool', 40 rotations). OUTER keys are never read (no milestone).
Alignment (verified): rows = the tool's labelled pass_end events sorted by tau; M0 equal-tool MAE with lab labels =
526.0 s = report 'masking_inner all (FIT)'.

Observation model (per particle):  log(x + C) = log(g(W, theta, tau) + C) + b + e,  e ~ N(0, s^2 * VIF)
  g  = mean-path time to W*: Lambda^-1(Lambda(tau) + (W* - W)^+ / exp(theta)) - tau
  b, s, VIF from the other three inner tools of the same fold (their own labels; VIF = (1+rho)/(1-rho), rho = lag-1
  autocorrelation of the log residuals: A1rwWF errors persist, independent updates would be overconfident).
  Caveat (disclosed): those three tools' forecasts come from networks trained with the validation tool among their
  training tools; only their errors (not the validation labels) enter the calibration.
Per-third calibration: leave-one-tool-out forecasts of the same three tools (process refit without the tool).

    python -B -m rca_analysis.hdp_lab.l5_fm_obs [--workers 6]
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
from .l2_heads import feats, monitor_of  # noqa: E402
from .l2b_ridge import meas_from, oof_readouts, train_ridge  # noqa: E402

SRC = ROOT / "docs/v8/A1rwWF/posthoc_forecasts.json"
C_LOG = 60.0  # s, log offset
N_FC = 3000


def g_rul(W, th, tau, P, Wstar):
    L = lam(tau, P["c"]) + np.maximum(Wstar - W, 0.0) / np.exp(th)
    return np.maximum(INS.TREF * L ** (1.0 / P["c"]) - tau, 0.0)


def obs_calib(pairs):
    """pairs: list of (x array, y array) per tool -> bias, s, vif on log scale."""
    res = [np.log(x + C_LOG) - np.log(y + C_LOG) for x, y in pairs]
    allr = np.concatenate(res)
    b, s = float(allr.mean()), float(allr.std(ddof=1))
    num = sum(np.sum((r[1:] - b) * (r[:-1] - b)) for r in res if len(r) > 2)
    den = sum(np.sum((r - b) ** 2) for r in res)
    rho = float(np.clip(num / den, 0.0, 0.95)) if den > 0 else 0.0
    return dict(b=b, s=s, rho=rho, vif=(1 + rho) / (1 - rho))


def forecast(P, events, xobs, oc, Wstar, horizon, seed, n=N_FC, photo=None, meas=None):
    """xobs: {pass_end event_id: A1rwWF mean RUL}; photo/meas: optional ridge photo readouts {event_id: r}."""
    rng = np.random.default_rng(seed)
    W = np.maximum(rng.normal(P["w0"], P["s0"], n), 0.0)
    th = rng.normal(P["mu"], P["sigma"], n)
    off = rng.normal(0, meas["tau"], n) if meas else np.zeros(n)
    wt = np.full(n, 1.0 / n)
    t_state, out, pending = 0.0, [], {}
    sd = oc["s"] * np.sqrt(oc["vif"])

    def reweight(ll):
        nonlocal wt, W, th, off
        wt = wt * np.exp(ll - ll.max())
        wt /= wt.sum()
        if 1.0 / np.sum(wt ** 2) < n / 2:
            idx = np.searchsorted(np.cumsum(wt), (rng.random() + np.arange(n)) / n).clip(0, n - 1)
            W, th, off = W[idx], th[idx], off[idx]
            for name in ("th", "off"):
                v = th if name == "th" else off
                mv, vv = v.mean(), v.var()
                nv = LW_A * v + (1 - LW_A) * mv + rng.normal(0, np.sqrt((1 - LW_A ** 2) * vv), n)
                if name == "th":
                    th = nv
                else:
                    off = nv
            wt = np.full(n, 1.0 / n)

    for e in events:
        eid = e["event_id"]
        if e["kind"] == "pass_end":
            tau = float(e["tau_s"])
            dL = lam(tau, P["c"]) - lam(t_state, P["c"])
            if dL > 0:
                W = W + rng.gamma(np.exp(th) * dL / P["xi2"], P["xi2"])
            t_state = max(tau, t_state)
            if eid in xobs:
                gx = g_rul(W, th, tau, P, Wstar)
                reweight(-0.5 * ((np.log(xobs[eid] + C_LOG) - np.log(gx + C_LOG) - oc["b"]) / sd) ** 2)
            mean, (lo, med, hi) = survival_summary(W, th, wt, tau, P, Wstar, horizon)
            out.append((eid, tau, mean, med, lo, hi))
            pending[eid.split("/")[0]] = eid
        elif photo is not None:
            pe = pending.pop(eid.split("/")[0], None)
            if pe and pe in photo and np.isfinite(photo[pe]):
                reweight(-0.5 * ((photo[pe] - meas["a"] - meas["b"] * W - off) / meas["sigma"]) ** 2)
    return out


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
    G["by_tool"] = {u: [e for e in G["events"] if e["tool"] == u] for u in G["tails"]}
    src = json.loads(SRC.read_text())
    G["M0"], G["M3"] = src["M0 raw"]["inner"], src["M3 constant-gain RUL-clock filter"]["inner"]
    del src  # outer keys dropped unread
    G["l1"] = {(p["fold"], p["role"]): p for p in json.loads((OUT / "l1.json").read_text())["params"]}
    data, dino = FE.load_all()
    G["data"], G["XI"] = data, feats(data, dino)["I"]
    G["wear"] = {u: np.array([G["readings"][u].get(str(e), np.nan) for e in data[u].ids]) for u in data}
    G["ids"] = {u: [str(e) for e in data[u].ids] for u in data}


def _rows(u):
    G = _G
    return sorted([e for e in G["by_tool"][u] if e["kind"] == "pass_end" and e["event_id"] in G["lab"]],
                  key=lambda e: e["tau_s"])


def _xobs(src, k, u):
    rows = _rows(u)
    x = np.asarray(src[f"{k}|{u}"]["x"], float)
    assert len(x) == len(rows), (k, u)
    return {e["event_id"]: float(v) for e, v in zip(rows, x)}, rows


def _series(u):
    G = _G
    pts = [(e["tau_s"], G["readings"][u][e["event_id"]]) for e in G["by_tool"][u]
           if e["kind"] == "pass_end" and e["event_id"] in G["readings"][u] and e["tau_s"] <= G["tails"][u]["endpoint_s"]]
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def rotation(k, r):
    G = _G
    fold = G["folds"][k]
    val = fold["inner"][r]["validation"][0]
    others = [fold["inner"][q]["validation"][0] for q in range(4) if q != r]
    rest = sorted(set(fold["train"]) - {val})
    p1 = G["l1"][(k, f"inner{r}")]
    seed = k * 10 + r
    lab, tails = G["lab"], G["tails"]
    life = float(np.mean([tails[u]["endpoint_s"] for u in rest]))
    horizon = 2 * max(tails[u]["endpoint_s"] for u in rest)
    series = {u: _series(u) for u in rest}
    P = dict(L1.fit_gp(series, p1["s_obs"], p1["c"]), xi2=p1["xi2"])

    pairs = []
    for u in others:
        xo, rows = _xobs(G["M0"], k, u)
        pairs.append((np.array([xo[e["event_id"]] for e in rows]), np.array([lab[e["event_id"]] for e in rows])))
    oc = obs_calib(pairs)

    # ridge photo readout (as in L2b; validation readout trained on fit tools)
    mon = monitor_of(k, r, rest)
    fit = [u for u in rest if u != mon]
    w_fit = {u: np.where(G["data"][u].tau <= tails[u]["endpoint_s"], G["wear"][u], np.nan) for u in rest}
    pred, _ = train_ridge(G["XI"], w_fit, fit, mon)
    meas = meas_from(oof_readouts("ridge", G["XI"], w_fit, fit, mon, seed), w_fit, fit)
    photo = dict(zip(G["ids"][val], pred(G["XI"][val])))

    xv, rows_v = _xobs(G["M0"], k, val)
    y = [lab[e["event_id"]] for e in rows_v]
    arms = {}

    def as_rows(src):
        p = src[f"{k}|{val}"]
        return [(e["event_id"], float(e["tau_s"]), float(m), float(m), float(lo), float(hi))
                for e, m, lo, hi in zip(rows_v, p["x"], p["lo_cal"], p["hi_cal"])]
    arms["A1rwWF"] = metrics(as_rows(G["M0"]), y, life)
    arms["A1rwWF+M3"] = metrics(as_rows(G["M3"]), y, life)

    for name, use_photo in (("HDP|A", False), ("HDP|A+I", True)):
        out = forecast(P, G["by_tool"][val], xv, oc, G["Wstar"], horizon, seed,
                       photo=photo if use_photo else None, meas=meas if use_photo else None)
        keep = [x for x in out if x[0] in lab]
        assert [x[0] for x in keep] == [e["event_id"] for e in rows_v]
        arms[name] = metrics(keep, y, life)
        if not use_photo:
            # per-third factors: leave-one-tool-out forecasts of the three other inner tools (A-only arm)
            lr, ly, lt = [], [], []
            for u in others:
                Pu = dict(L1.fit_gp({v: series[v] for v in rest if v != u}, p1["s_obs"], p1["c"]), xi2=p1["xi2"])
                ocu = obs_calib([pq for q, pq in zip(others, pairs) if q != u])
                xo, _ = _xobs(G["M0"], k, u)
                ru = [x for x in forecast(Pu, G["by_tool"][u], xo, ocu, G["Wstar"], horizon, seed, n=1000) if x[0] in lab]
                lr += ru
                ly += [lab[x[0]] for x in ru]
                lt += [u] * len(ru)
            s3 = L1.fit_third_scale(lr, ly, lt)
            arms[name + "+cal"] = metrics([x for x in L1.widen(out, s3) if x[0] in lab], y, life)
            arms[name + "+cal"]["third_scale"] = [s3[0], s3[1], s3[2]]
    return dict(fold=k, role=f"inner{r}", val=val, obs_calib=oc, arms=arms)


def run(workers):
    folds = Release().read(f"{DS}/folds.json")
    jobs = [(k, r) for k in range(len(folds)) for r in range(4)]
    res = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex:
        for f in [ex.submit(rotation, k, r) for k, r in jobs]:
            x = f.result()
            res.append(x)
            a = x["arms"]
            print(f"fold {x['fold']} {x['role']} val {x['val']}: A1rwWF {a['A1rwWF']['mae_mean']:.0f} "
                  f"HDP|A {a['HDP|A']['mae_mean']:.0f} HDP|A+I {a['HDP|A+I']['mae_mean']:.0f} "
                  f"(rho {x['obs_calib']['rho']:.2f})", flush=True)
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
    (OUT / "l5.json").write_text(json.dumps(dict(scope="inner out-of-fold, v8 LOTO folds, A1rwWF inner forecasts as observations",
                                                  summary=summary, rotations=res), indent=1))
    return summary


if __name__ == "__main__":
    nw = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else min(6, os.cpu_count() or 1)
    s = run(nw)
    for name, v in s.items():
        t = v["thirds"]
        print(f"{name:14s} MAE {v['mae_mean']:.0f} med {v['mae_median']:.0f} cov {v['cov90']:.2f} bias {v['bias']:+.0f} "
              f"jit {v['jitter']:.0f} | early {t['early']['mae']:.0f} mid {t['mid']['mae']:.0f} "
              f"late {t['late']['mae']:.0f} (cov {t['late']['cov90']:.2f}) | elapsed {v['elapsed_mae']:.0f}")
