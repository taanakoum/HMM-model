"""Label-free early offset predictor and tool-level intervals (registered in README.md before any score).

Per inner rotation:
  1. every training tool gets an out-of-fold P prediction (P fitted on the other training tools) and
     its offset b_v = mean log1p(y) - log1p(pred) over its labelled events;
  2. early features of every tool come from its own force events at operations <= 4 only (label-free);
  3. an offset model (fixed-penalty ridge, standardised features) maps early features -> b on the
     training tools; it predicts the validation tool's offset, applied to events after operation 4;
  4. sigma_b / sigma_e from the training tools' out-of-fold residuals size the tool-level intervals.
scale="log": offsets on log1p seconds (follow-up 1); scale="seconds": additive offsets (follow-up 2).
"""

import numpy as np
from scipy.stats import spearmanr

from . import harness as H
from .conformal import conformal_quantile

Q = 4
Z90 = 1.6448536269514722  # one-sided 95 % normal quantile -> central 90 %
PENALTY = 1.0
FEATURES = {"early": ("level", "slope"), "early+dur": ("level", "slope", "duration"),
            "level": ("level",), "slope": ("slope",)}


def early_features(d):
    """dict name -> vector, from the tool's force events at operations <= Q (NaN where unavailable)."""
    keep = (d.operation <= Q) & d.force
    rms = d.absolute[keep, :, 1]  # (m, 3) log RMS per axis
    ops = d.operation[keep].astype(float)
    level = np.full(3, np.nan)
    slope = np.full(3, np.nan)
    for c in range(3):
        ok = np.isfinite(rms[:, c])
        if ok.sum() >= 1:
            level[c] = rms[ok, c].mean()
        if ok.sum() >= 2 and np.ptp(ops[ok]) > 0:
            slope[c] = np.polyfit(ops[ok], rms[ok, c], 1)[0]
    first = d.operation <= Q
    dur = np.diff(np.r_[0.0, d.tau])[first]
    return dict(level=level, slope=slope, duration=np.array([dur.mean() if len(dur) else np.nan]))


def feature_matrix(feats, names, tools):
    return np.array([np.concatenate([feats[u][n] for n in names]) for u in tools])


def fit_offset_model(F, b, penalty=PENALTY):
    """Ridge on standardised features (NaN -> training mean); returns predict(F_new)."""
    mean = np.nanmean(F, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    F0 = np.where(np.isfinite(F), F, mean)
    sd = F0.std(axis=0)
    use = sd > 1e-12
    Z = (F0[:, use] - mean[use]) / sd[use]
    bbar = b.mean()
    coef = np.linalg.solve(Z.T @ Z / len(b) + penalty * np.eye(use.sum()), Z.T @ (b - bbar) / len(b))

    def predict(Fn):
        Fn = np.where(np.isfinite(Fn), Fn, mean)
        return bbar + ((Fn[:, use] - mean[use]) / sd[use]) @ coef
    return predict


SCALES = {"log": (np.log1p, np.expm1), "seconds": (lambda v: np.asarray(v, float), lambda v: np.asarray(v, float))}


def loto(data, labels, train, penalty, scale="log"):
    """Out-of-fold P predictions of each training tool: {tool: signed residuals on `scale`}."""
    T = SCALES[scale][0]
    out = {}
    for u in train:
        rest = [v for v in train if v != u]
        ctx = H.context({v: data[v] for v in rest}, H.ARMS["P"])
        m = H.fit_arm(data, labels, rest, "P", penalty, ctx)
        idx, y = H.labelled(data[u], labels[u])
        out[u] = T(y) - T(H.predict_s(m, data[u], "P", ctx)[idx])
    return out


def decompose(resid):
    """One-way random-effects split of per-tool residual lists: (sigma_b, sigma_e)."""
    means = np.array([r.mean() for r in resid])
    within = np.mean([r.var(ddof=1) for r in resid if len(r) > 1])
    nbar_inv = np.mean([1 / len(r) for r in resid])
    sb2 = max(means.var(ddof=1) - within * nbar_inv, 0.0)
    return float(np.sqrt(sb2)), float(np.sqrt(within))


def run(ds, data, labels, fold, p_rows, audit=None, scale="log"):
    T, inv = SCALES[scale]
    penalty = {r["rotation"]: r["penalty"] for r in p_rows}
    feats = {u: early_features(data[u]) for u in fold["train"]}
    rows = []
    for r, rot in enumerate(fold["inner"]):
        train, val = rot["train"], rot["validation"]
        res = loto(data, labels, train, penalty[r], scale)
        b_train = np.array([res[v].mean() for v in train])
        sb, se = decompose([res[v] for v in train])
        q_pool = conformal_quantile(np.abs(np.concatenate([res[v] for v in train])))
        models = {k: fit_offset_model(feature_matrix(feats, names, train), b_train) for k, names in FEATURES.items()}
        # residual tool spread after the primary offset model, out of fold over the training tools
        loo = []
        for i, v in enumerate(train):
            keep = [j for j in range(len(train)) if j != i]
            f = fit_offset_model(feature_matrix(feats, FEATURES["early"], [train[j] for j in keep]), b_train[keep])
            loo.append(res[v] - f(feature_matrix(feats, FEATURES["early"], [v]))[0])
        sb_after, se_after = decompose(loo)
        ctx = H.context({u: data[u] for u in train}, H.ARMS["P"])
        m = H.fit_arm(data, labels, train, "P", penalty[r], ctx)
        if audit is not None:
            audit.log(ds=ds, rotation=r, arm="P+offset", phase="offset", penalty=penalty[r], fit_scope=train,
                      query_scope=val, ctx_scope=ctx["fit_tools"], target_prefix_ops=f"<= {Q}")
        for u in val:
            idx, y = H.labelled(data[u], labels[u])
            pred = H.predict_s(m, data[u], "P", ctx)[idx]
            late = data[u].operation[idx] > Q
            lp = T(pred)
            b_true = float(np.mean(T(y) - lp))
            offsets = dict(P=0.0, mean=float(b_train.mean()), oracle=b_true)
            for k, f in models.items():
                offsets[k] = float(f(feature_matrix(feats, FEATURES[k], [u]))[0])
            row = dict(rotation=r, tool=u, scale=scale, b_true=b_true, sigma_b=sb, sigma_e=se, sigma_b_after=sb_after,
                       offsets=offsets)
            for k, b in offsets.items():
                shifted = np.where(late, inv(lp + b), pred)
                row[f"mae_{k}"] = float(np.mean(np.abs(np.maximum(shifted, 0) - y)))
            s = T(y)
            centre_early = np.where(late, lp + offsets["early"], lp)
            for name, centre, q in (("pooled", lp, np.full(len(y), q_pool)),
                                    ("tool_level", lp, np.full(len(y), Z90 * (sb + se))),
                                    ("tool_level_early", centre_early,
                                     np.where(late, Z90 * (sb_after + se_after), Z90 * (sb + se)))):
                lo, hi = np.maximum(inv(centre - q), 0), inv(centre + q)
                row[f"cover_{name}"] = float(np.mean(np.abs(s - centre) <= q))
                row[f"width_{name}"] = float(np.median((hi - lo) / np.maximum(y, 1)))
            rows.append(row)
    return rows


def summarise(rows, n=1000, seed=0):
    """Equal-tool MAE per arm, paired bootstrap P+early vs P+mean, Spearman(predicted, true offset)."""
    by_tool = {}
    for r in rows:
        by_tool.setdefault(r["tool"], []).append(r)
    tools = sorted(by_tool)
    arms = [k[4:] for k in rows[0] if k.startswith("mae_")]
    mae = {a: {u: np.mean([r[f"mae_{a}"] for r in by_tool[u]]) for u in tools} for a in arms}
    d = np.array([mae["early"][u] - mae["mean"][u] for u in tools])
    boots = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    rho, p = spearmanr([r["offsets"]["early"] for r in rows], [r["b_true"] for r in rows])
    cal = {}
    for name in ("pooled", "tool_level", "tool_level_early"):
        cov = [np.mean([r[f"cover_{name}"] for r in by_tool[u]]) for u in tools]
        cal[name] = dict(mean=float(np.mean(cov)), worst=float(np.min(cov)),
                         width=float(np.median([r[f"width_{name}"] for r in rows])))
    lever = bool(np.quantile(boots, .975) < 0 and rho > 0)
    return dict(equal_tool={a: float(np.mean(list(v.values()))) for a, v in mae.items()},
                early_vs_mean=dict(delta=float(d.mean()), lo=float(np.quantile(boots, .025)),
                                   hi=float(np.quantile(boots, .975)), wins=int((d < 0).sum()), tools=len(d)),
                spearman=dict(rho=float(rho), p=float(p), n=len(rows)), calibration=cal, lever=lever,
                sigma_b=float(np.mean([r["sigma_b"] for r in rows])),
                sigma_b_after=float(np.mean([r["sigma_b_after"] for r in rows])))
