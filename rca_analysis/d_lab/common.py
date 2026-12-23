"""Project D laboratory (CPU, laptop): shared data, rotations, readouts, metrics, statistics and export.

Scope (owner decision 2026-12-23: 'local lab analogues only'): the v8 leave-one-tool-out INNER rotations (10 folds x 4,
validation tool per rotation, monitor by the train.py sha256 rule, 7 fit tools), the frozen lab features (force bank
36-d, DINOv2-S CLS+pools 768-d; rca_analysis/hdp_lab/features.py) and the registered 110 um labels. The pipeline's
fusion vector h is NOT available here: per-modality wear readouts replace it (disclosed in every report).
Comparators on identical events: A1rwWF raw and A1rwWF+M3 inner OOF forecasts (docs/v8/A1rwWF/posthoc_forecasts.json,
inner keys only), elapsed life and the median endpoint clock.
Integrity: outer keys are never read; validation-tool wear and labels are used only by the evaluator; fit tools'
wear and labels train readouts/priors/experts; the monitor tool (a training tool) is used only for early stopping
and hyperparameter choice.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wp02.data import CLOCK, Release  # noqa: E402
from wp09 import inspection as INS, paths  # noqa: E402

from rca_analysis.hdp_lab import features as FE  # noqa: E402
from rca_analysis.hdp_lab.l2_heads import feats, monitor_of  # noqa: E402

DS = "nonastreda"
OUT = Path(__file__).resolve().parent / "results"
SRC = ROOT / "docs/v8/A1rwWF/posthoc_forecasts.json"
H_UM = 110.0
C_LOG = 60.0
Z90 = 1.6448536269514722


# ---------------------------------------------------------------- data
class Data:
    """Everything the lab needs, loaded once per process."""

    def __init__(self):
        rel = Release()
        self.folds = rel.read(f"{DS}/folds.json")
        events = rel.read(f"{DS}/{CLOCK[DS]}/inputs.json")
        targets = rel.read(f"{DS}/{CLOCK[DS]}/targets.json")
        self.Wstar = INS.threshold(targets)
        assert abs(self.Wstar - H_UM) < 1e-9, self.Wstar
        self.tails = {t["tool"]: t for t in targets["tails"]}
        self.lab = {r["event_id"]: r["rul_s"] for r in targets["landmarks"] if r["rul_valid"]}
        readings = paths.wear_readings(DS)
        data, dino = FE.load_all()
        X = feats(data, dino)
        self.tools = sorted(data, key=lambda u: int(u[1:]))
        self.T = {}
        for u in self.tools:
            d = data[u]
            ids = [str(e) for e in d.ids]
            self.T[u] = dict(
                ids=ids, tau=np.asarray(d.tau, float), phase=np.array([int(e.split("B")[1][0]) for e in ids]),
                wear=np.array([readings[u].get(e, np.nan) for e in ids], float),
                F=X["F"][u], I=X["I"][u],
                labelled=np.array([e in self.lab for e in ids]),
                y=np.array([self.lab.get(e, np.nan) for e in ids], float),
                endpoint=float(self.tails[u]["endpoint_s"]))
        src = json.loads(SRC.read_text())
        self.stored = {}
        for name, key in (("A1rwWF", "M0 raw"), ("A1rwWF+M3", "M3 constant-gain RUL-clock filter")):
            self.stored[name] = src[key]["inner"]  # outer dropped unread
        del src

    def wear_scope(self, u):
        """Training-scope wear of a training tool: readings up to its endpoint (label scope, as in L1/L2)."""
        t = self.T[u]
        return np.where(t["tau"] <= t["endpoint"], t["wear"], np.nan)

    def rotations(self):
        out = []
        for k, fold in enumerate(self.folds):
            for r in range(4):
                val = fold["inner"][r]["validation"][0]
                rest = sorted(set(fold["train"]) - {val})
                mon = monitor_of(k, r, rest)
                out.append(dict(k=k, r=r, val=val, mon=mon, fit=[u for u in rest if u != mon], rest=rest,
                                others=[fold["inner"][q]["validation"][0] for q in range(4) if q != r]))
        return out

    def stored_rows(self, name, k, u):
        """Stored A1rwWF inner forecast of tool u in fold k on its labelled pass-end rows (sorted by tau)."""
        t = self.T[u]
        idx = np.flatnonzero(t["labelled"])
        idx = idx[np.argsort(t["tau"][idx], kind="stable")]
        p = self.stored[name][f"{k}|{u}"]
        x = np.asarray(p["x"], float)
        assert len(x) == len(idx), (name, k, u, len(x), len(idx))
        return idx, x, np.asarray(p["lo_cal"], float), np.asarray(p["hi_cal"], float)


# ---------------------------------------------------------------- readouts (ridge family, closed form)
ALPHAS = 10.0 ** np.arange(-1, 5.01, 0.5)


def _std(Xs):
    mu = np.mean([x.mean(0) for x in Xs], 0)
    sd = np.sqrt(np.mean([x.var(0) + (x.mean(0) - mu) ** 2 for x in Xs], 0)) + 1e-6
    return mu, sd


def fit_readout(D, m, fit, mon, w_of, variant):
    """Wear readout of modality m ('F' or 'I') trained on `fit` tools; alpha chosen on `mon` wear MAE.
    variant: 'ridge' (squared loss) | 'robust' (Student-t nu=4 IRLS + 0.25 Huber weight, the D02 loss) |
             'lag1' | 'phase' | 'lag8' (ridge + 0.3 x within-tool difference rows at that lag; 'phase' = lag 4 = same B).
    Returns predict(X) -> um (NaN where the modality is absent)."""
    rows = {}
    for u in fit + [mon]:
        X, w = D.T[u][m], w_of(u)
        rows[u] = np.isfinite(X).all(1) & np.isfinite(w)
    Xf = [D.T[u][m][rows[u]] for u in fit]
    mu, sd = _std(Xf)
    Z = lambda a: (a - mu) / sd  # noqa: E731
    xs, ys, sw = [], [], []
    for u in fit:
        x, y = Z(D.T[u][m][rows[u]]), w_of(u)[rows[u]]
        n = len(y)
        xs.append(x), ys.append(y), sw.append(np.full(n, 1.0 / n))
        lag = {"lag1": 1, "phase": 4, "lag8": 8}.get(variant)
        if lag:
            # differences between readings `lag` positions apart in the tool's own pass order (both present)
            full = np.flatnonzero(rows[u])
            pos = {i: j for j, i in enumerate(full)}
            pairs = [(pos[i], pos[i + lag]) for i in full if i + lag in pos]
            if pairs:
                a, b = np.array(pairs).T
                xs.append(x[b] - x[a]), ys.append(y[b] - y[a]), sw.append(np.full(len(a), 0.3 / len(a)))
    xs, ys, sw = np.concatenate(xs), np.concatenate(ys), np.concatenate(sw)
    sw = sw / sw.mean()
    xm, ym = Z(D.T[mon][m][rows[mon]]), w_of(mon)[rows[mon]]

    def solve(a, wts):
        ww = sw * wts
        xb, yb = np.average(xs, 0, ww), np.average(ys, weights=ww)
        xc, yc = (xs - xb) * np.sqrt(ww)[:, None], (ys - yb) * np.sqrt(ww)
        U, S, Vt = np.linalg.svd(xc, full_matrices=False)
        beta = Vt.T @ (S / (S ** 2 + a) * (U.T @ yc))
        return beta, yb - xb @ beta

    def fit_alpha(a):
        wts = np.ones(len(ys))
        beta, c = solve(a, wts)
        if variant == "robust":
            for _ in range(8):
                res = ys - xs @ beta - c
                s = 1.4826 * np.median(np.abs(res)) + 1e-6
                t_w = (4 + 1) / (4 + (res / s) ** 2)  # Student-t (nu=4) IRLS weight
                hub = np.minimum(1.0, 1.0 / np.maximum(np.abs(res / s), 1e-9))  # Huber_1 weight
                wts = t_w + 0.25 * hub
                beta, c = solve(a, wts)
        return beta, c
    fits = {a: fit_alpha(a) for a in ALPHAS}
    best = min(ALPHAS, key=lambda a: np.mean(np.abs(xm @ fits[a][0] + fits[a][1] - ym)))
    beta, c = fits[best]

    def predict(x):
        out = np.full(len(x), np.nan)
        ok = np.isfinite(x).all(1)
        if ok.any():
            out[ok] = Z(x[ok]) @ beta + c
        return out
    return predict


def calib(oof, w_of, tools):
    """Measurement model r = a + b W + eps from cross-fitted readouts; returns a, b, sigma (within-tool), rho."""
    r = np.concatenate([oof[u][np.isfinite(oof[u]) & np.isfinite(w_of(u))] for u in tools])
    w = np.concatenate([w_of(u)[np.isfinite(oof[u]) & np.isfinite(w_of(u))] for u in tools])
    tl = np.concatenate([[u] * int((np.isfinite(oof[u]) & np.isfinite(w_of(u))).sum()) for u in tools])
    b, a = np.polyfit(w, r, 1)
    b = max(b, 0.05)
    res = (r - a) / b - w  # de-attenuated residual (um)
    sig = float(np.sqrt(np.mean([res[tl == u].var(ddof=1) + res[tl == u].mean() ** 2 for u in tools])))
    num = sum(np.sum((res[tl == u][1:] - res[tl == u].mean()) * (res[tl == u][:-1] - res[tl == u].mean())) for u in tools)
    den = sum(np.sum((res[tl == u] - res[tl == u].mean()) ** 2) for u in tools)
    rho = float(np.clip(num / den, 0, 0.95)) if den > 0 else 0.0
    return dict(a=float(a), b=float(b), sigma=sig, rho=rho)


def streams(D, rot, variant, return_fns=False):
    """Cross-fitted wear observation streams for one rotation.
    Returns {tool: dict(ids, tau, phase, obs=[(order, tau, mod, W_hat, sd)])} for val, mon and every fit tool, plus
    per-modality calibration (fit tools' OOF) and validation wear MAE. Causal order per pass p: force(p) at the pass
    end, then the pass-end query, then photo(p) at the inspection (the query of pass p never sees photo p)."""
    fit, mon, val = rot["fit"], rot["mon"], rot["val"]
    w_of = D.wear_scope
    out, cal, wear_mae = {}, {}, {}
    pred_on, fns = {}, {}
    for m in ("F", "I"):
        full = fit_readout(D, m, fit, mon, w_of, variant)
        fns[m] = full
        oof = {u: fit_readout(D, m, [v for v in fit if v != u], mon, w_of, variant)(D.T[u][m]) for u in fit}
        cal[m] = calib(oof, w_of, fit)
        c = cal[m]
        pred_on[m] = {u: (oof[u] if u in oof else full(D.T[u][m])) for u in fit + [mon, val]}
        rv = (pred_on[m][val] - c["a"]) / c["b"]
        ok = np.isfinite(rv) & np.isfinite(D.T[val]["wear"])
        wear_mae[m] = float(np.mean(np.abs(rv[ok] - D.T[val]["wear"][ok])))
    for u in fit + [mon, val]:
        out[u] = obs_from(D, u, {m: pred_on[m][u] for m in ("F", "I")}, cal)
    if return_fns:
        return out, cal, wear_mae, fns
    return out, cal, wear_mae


def obs_from(D, u, readouts, cal):
    """Observation list from per-modality readouts (um, raw head scale) of tool u."""
    t = D.T[u]
    obs = []
    for i in range(len(t["ids"])):
        for m, order in (("F", 0), ("I", 2)):
            r = readouts[m][i]
            if np.isfinite(r):
                c = cal[m]
                obs.append(dict(i=i, order=order, tau=float(t["tau"][i]), mod=m, W=float((r - c["a"]) / c["b"]),
                                sd=c["sigma"], src=f"{u}|{t['ids'][i]}|{m}"))
    return obs


# ---------------------------------------------------------------- metrics
def thirds_masks(tau, y):
    frac = tau / (tau + y)
    return {"first": frac < 1 / 3, "mid": (frac >= 1 / 3) & (frac < 2 / 3), "last": frac >= 2 / 3,
            "last600": y <= 600, "last300": y <= 300}


def score(tau, y, med, lo=None, hi=None, nll=None):
    """Per-instance metrics on labelled rows (median point forecast; bias = prediction - truth)."""
    tau, y, med = np.asarray(tau, float), np.asarray(y, float), np.asarray(med, float)
    e = med - y
    r = dict(mae=float(np.mean(np.abs(e))), bias=float(np.mean(e)), n=int(len(y)))
    if lo is not None:
        r["cov90"] = float(np.mean((lo <= y) & (y <= hi)))
        r["width90"] = float(np.mean(hi - lo))
    if nll is not None:
        r["nll"] = float(np.mean(nll))
    for name, s in thirds_masks(tau, y).items():
        if s.any():
            r[name] = dict(mae=float(np.mean(np.abs(e[s]))), bias=float(np.mean(e[s])),
                           cov90=(float(np.mean((lo[s] <= y[s]) & (y[s] <= hi[s]))) if lo is not None else None))
    return r


def per_tool(instances):
    """instances: list of (tool, metrics dict) -> {tool: averaged metrics} (equal weight per rotation within tool)."""
    by = {}
    for u, m in instances:
        by.setdefault(u, []).append(m)
    out = {}
    for u, ms in by.items():
        agg = {}
        for k in ms[0]:
            if isinstance(ms[0][k], (int, float)) and ms[0][k] is not None:
                agg[k] = float(np.mean([m[k] for m in ms if m.get(k) is not None]))
            elif isinstance(ms[0][k], dict):
                agg[k] = {kk: float(np.mean([m[k][kk] for m in ms if m.get(k) and m[k].get(kk) is not None]))
                          for kk in ms[0][k] if ms[0][k][kk] is not None}
        out[u] = agg
    return out


def equal_tool(pt):
    """Equal-tool mean of per-tool metrics (Chapter 9.1 estimator)."""
    tools = sorted(pt)
    out = {}
    for k, v in pt[tools[0]].items():
        if isinstance(v, float):
            out[k] = float(np.mean([pt[u][k] for u in tools if k in pt[u]]))
        elif isinstance(v, dict):
            out[k] = {kk: float(np.mean([pt[u][k][kk] for u in tools if k in pt[u] and kk in pt[u][k]])) for kk in v}
    return out


def paired(pt_new, pt_ctl, key="mae", n_boot=10000, seed=0):
    """Chapter 9.1: per-tool deltas, mean/median/worst, wins, 10k tool bootstrap CI, exact 2^G sign-flip p."""
    tools = sorted(set(pt_new) & set(pt_ctl))
    d = np.array([pt_new[u][key] - pt_ctl[u][key] for u in tools])
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    G = len(d)
    signs = ((np.arange(2 ** G)[:, None] >> np.arange(G)) & 1) * 2 - 1
    flips = np.abs((signs * np.abs(d)[None]).mean(1))
    p = float(np.mean(flips >= abs(d.mean()) - 1e-12))
    loo = {u: float(np.delete(d, i).mean()) for i, u in enumerate(tools)}
    return dict(deltas={u: float(x) for u, x in zip(tools, d)}, mean=float(d.mean()), median=float(np.median(d)),
                worst=float(d.max()), wins=int((d < 0).sum()), ci95=[float(np.percentile(boot, 2.5)),
                                                                     float(np.percentile(boot, 97.5))],
                signflip_p=p, leave_one_tool_out_mean=loo)


def holm(ps):
    """Holm adjustment of {name: p}."""
    names = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, n in enumerate(names):
        run = max(run, min(1.0, (len(ps) - i) * ps[n]))
        out[n] = run
    return out


# ---------------------------------------------------------------- alarms (Chapter 8.3 development policy)
THETAS = np.round(np.arange(0.1, 0.91, 0.1), 2)


def alarm_outcome(y, risk600, theta, two=True):
    """First alarm when 600-s risk > theta on two successive fresh updates (or one); classify the lead (true RUL at
    the alarm) in the [60, 600] s window: 'good', 'premature' (>600), 'late' (<60), 'miss' (never)."""
    fire = risk600 > theta
    first = None
    for i in range(len(fire)):
        if fire[i] and (not two or (i > 0 and fire[i - 1])):
            first = i
            break
    if first is None:
        return "miss", None
    lead = float(y[first])
    return ("good" if 60 <= lead <= 600 else "premature" if lead > 600 else "late"), lead


def tune_theta(cases, two=True):
    """cases: [(y, risk600)] of development (fit/monitor) tools -> theta minimising misses + premature + late."""
    def cost(th):
        c = 0
        for y, rk in cases:
            o, _ = alarm_outcome(y, rk, th, two)
            c += o != "good"
        return c
    return float(min(THETAS, key=cost))


# ---------------------------------------------------------------- export (section 2.3 common interface)
def export_rows(arm, k, r, u, D, idx, pred, path):
    """Append one JSON line per labelled query: the common prediction interface (fields not produced = null)."""
    t = D.T[u]
    with open(path, "a", encoding="utf-8") as f:
        for j, i in enumerate(idx):
            row = dict(dataset=DS, group=u, tool=u, fold=k, rotation=r, arm=arm, event_id=t["ids"][i],
                       tau_s=float(t["tau"][i]), endpoint=f"wear_{int(H_UM)}um",
                       wear_loc_um=_g(pred, "wear_loc", j), wear_scale_um=_g(pred, "wear_scale", j),
                       rate_um_per_ks=_g(pred, "rate", j), rate_sd=_g(pred, "rate_sd", j),
                       state_probs=_g(pred, "states", j), mechanism_probs=None,
                       rul_median_s=_g(pred, "med", j), rul_mean_s=_g(pred, "mean", j),
                       rul_q05_s=_g(pred, "lo", j), rul_q95_s=_g(pred, "hi", j),
                       risk300=_g(pred, "risk300", j), risk600=_g(pred, "risk600", j), alarm=_g(pred, "alarm", j),
                       anomaly_score=None, modality_contributions=None, evidence_age_s=_g(pred, "age", j),
                       support=_g(pred, "support", j), fallback_reason=_g(pred, "fallback", j),
                       valid=dict(rul=True, wear=pred.get("wear_loc") is not None, states=pred.get("states") is not None))
            f.write(json.dumps(row) + "\n")


def _g(p, k, j):
    v = p.get(k)
    if v is None:
        return None
    x = v[j]
    if isinstance(x, np.ndarray):
        return [float(a) for a in x]
    if isinstance(x, (list, tuple)):
        return [float(a) for a in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, str):
        return x
    return None if x is None or not np.isfinite(x) else float(x)


def h(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12]
