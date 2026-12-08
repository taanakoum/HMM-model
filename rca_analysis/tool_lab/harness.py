"""Grouped-ridge probe harness: the E0-E4 comparison rebuilt on wp02 primitives.

Arm = list of feature blocks. Each rotation: the fit-only context (bank fallback, descriptor fallbacks,
MiniRocket kernels) is built from the fit scope, the penalty is tuned on two hash-selected tuning tools
(wp02.run.candidate_models rule), the arm is refit on all rotation training tools and scored on the
rotation's validation tools. The ridge itself is wp02.probes.fit_probe's estimator (tool-balanced squared
loss on RUL/100, free intercept, ridge on slopes, wp02 Scaler with known-flags), generalised to any block
list; tests/test_lab.py checks it reproduces fit_probe exactly on the wp02 arm `usage_rel`.
"""

import hashlib
import warnings
from dataclasses import dataclass, field

import numpy as np

from wp02.features import fallback_reference, replay
from wp02.probes import Scaler

PENALTIES = (0.01, 0.1, 1.0, 10.0)
Q = 4  # reference opportunities (contract 17.2)


# ----------------------------------------------------------------------------- references
def balanced_median(per_tool):
    """Tool-balanced componentwise median of early rows; per_tool = list of (rows, k) arrays."""
    k = per_tool[0].shape[1] if per_tool else 0
    out = np.full(k, np.nan)
    for j in range(k):
        values, weights = [], []
        for a in per_tool:
            v = a[:, j][np.isfinite(a[:, j])]
            if len(v):
                values.extend(v)
                weights.extend([1 / len(v)] * len(v))
        if values:
            order = np.argsort(values)
            cum = np.cumsum(np.asarray(weights)[order])
            vals = np.asarray(values)[order]
            half = cum[-1] / 2
            i = np.searchsorted(cum, half - 1e-12)
            out[j] = ((vals[i] + vals[i + 1]) / 2
                      if i + 1 < len(vals) and np.isclose(cum[i], half, rtol=0, atol=1e-12) else vals[i])
    return out


def prefix_relative(ops, values, fallback):
    """[current, current - reference]: reference = median of the tool's own strictly earlier readings at
    operations <= Q (per column), training fallback until one exists. Same rule as wp02.features.replay."""
    if np.any(np.diff(ops) <= 0):
        raise ValueError("Expected increasing logical operations")
    n, k = values.shape
    rel = np.full((n, k), np.nan)
    history = []
    for i, op in enumerate(ops):
        base = fallback.copy()
        if history:
            h = np.asarray(history)
            with warnings.catch_warnings():  # an all-NaN column keeps the fallback (intended)
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(np.where(np.isfinite(h), h, np.nan), axis=0)
            base = np.where(np.isfinite(med), med, base)
        rel[i] = values[i] - base
        if op <= Q and np.isfinite(values[i]).any():
            history.append(values[i].copy())
    return np.hstack((values, rel))


# ----------------------------------------------------------------------------- feature blocks
def _flat(d, name):
    return getattr(d, name).reshape(len(d.ids), -1)


BLOCKS = {}


def block(name):
    def deco(f):
        BLOCKS[name] = f
        return f
    return deco


@block("usage")
def _usage(d, ctx):
    n = len(d.ids)
    return np.column_stack((np.broadcast_to(d.context[:3], (n, 3)), d.tau / 100)), \
        np.broadcast_to(d.context[3:], (n, 3))


@block("bank_rel")
def _bank(d, ctx):
    return replay(d.operation, d.absolute, d.joint, ctx["bank_fallback"])


def _rel_block(name):
    def f(d, ctx):
        return prefix_relative(d.operation, _flat(d, name), ctx[name + "_fallback"]), np.empty((len(d.ids), 0))
    return f


for _n in ("catch", "spectral", "cross"):
    BLOCKS[_n + "_rel"] = _rel_block(_n)


@block("rocket")
def _rocket(d, ctx):
    tr = ctx["rocket"]
    x = np.full((len(d.ids), tr.n_out), np.nan)
    if d.force.any():
        x[d.force] = tr.transform(d.window[d.force])
    return x, np.empty((len(d.ids), 0))


IMAGE_FEATURES = {}  # {tool: (n_events, k) array aligned with ToolData.ids}; set by image_wear.py


@block("img")
def _img(d, ctx):
    return IMAGE_FEATURES[d.tool], np.empty((len(d.ids), 0))


ARMS = {
    "I": ["usage", "img"],
    "PI": ["usage", "bank_rel", "img"],
    "U": ["usage"],
    "P": ["usage", "bank_rel"],
    "C": ["usage", "catch_rel"],
    "CP": ["usage", "bank_rel", "catch_rel"],
    "SP": ["usage", "bank_rel", "spectral_rel"],
    "XP": ["usage", "bank_rel", "cross_rel"],
    "R": ["usage", "rocket"],
}


def context(fit_data, blocks, log=None):
    """Everything an arm fits label-free, from the fit tools only."""
    ctx = dict(fit_tools=sorted(fit_data))
    if "bank_rel" in blocks:
        ctx["bank_fallback"] = fallback_reference(list(fit_data.values()))
    for n in ("catch", "spectral", "cross"):
        if n + "_rel" in blocks:
            ctx[n + "_fallback"] = balanced_median(
                [_flat(d, n)[d.operation <= Q] for d in fit_data.values()])
    if "rocket" in blocks:
        from .minirocket import RocketFeatures
        ctx["rocket"] = RocketFeatures().fit(np.concatenate([d.window[d.force] for d in fit_data.values()]))
    return ctx


def design(d, arm, ctx):
    xs, fs = zip(*(BLOCKS[b](d, ctx) for b in ARMS[arm]))
    return np.hstack(xs), np.hstack(fs)


# ----------------------------------------------------------------------------- estimator
@dataclass
class Ridge:
    scaler: Scaler
    coef: np.ndarray
    intercept: float

    def predict(self, x, flags):
        return self.intercept + self.scaler.apply(x, flags) @ self.coef


def fit_ridge(blocks, bits, targets, penalty):
    """wp02.probes.fit_probe estimator. blocks/bits/targets: per-tool lists (rows already label-selected)."""
    scaler = Scaler.fit(blocks)
    X = np.vstack([scaler.apply(x, f) for x, f in zip(blocks, bits, strict=True)])
    coef, intercept = solve_weighted(X, targets, penalty)
    return Ridge(scaler, coef, intercept)


def solve_weighted(X, targets, penalty):
    """Tool-balanced ridge on a ready design matrix X (rows ordered as the per-tool `targets`, seconds)."""
    w = np.concatenate([np.full(len(y), 1 / (len(targets) * len(y))) for y in targets])
    y = np.concatenate(targets) / 100
    xbar, ybar = w @ X, w @ y
    X = X - xbar
    if X.shape[1] <= X.shape[0]:
        coef = np.linalg.solve(X.T @ (w[:, None] * X) + penalty * np.eye(X.shape[1]), X.T @ (w * (y - ybar)))
    else:  # push-through identity, same solution: X'W (X X' W + pI)^-1 (y - ybar)
        coef = (X.T * w) @ np.linalg.solve(X @ (X.T * w) + penalty * np.eye(len(y)), y - ybar)
    return coef, float(ybar - xbar @ coef)


def labelled(d, lab):
    idx = np.array([i for i, e in enumerate(d.ids) if e in lab], dtype=int)
    return idx, np.array([lab[d.ids[i]] for i in idx], dtype=float)


def fit_arm(data, labels, units, arm, penalty, ctx):
    blocks, bits, targets = [], [], []
    for u in units:
        idx, y = labelled(data[u], labels[u])
        x, f = design(data[u], arm, ctx)
        blocks.append(x[idx])
        bits.append(f[idx])
        targets.append(y)
    return fit_ridge(blocks, bits, targets, penalty)


def predict_s(model, d, arm, ctx):
    x, f = design(d, arm, ctx)
    return np.maximum(0, 100 * model.predict(x, f))


def tuning_tools(ds, rotation, train):
    return sorted(train, key=lambda u: hashlib.sha256(f"0|{ds}|{rotation}|{u}".encode()).digest())[:2]


# ----------------------------------------------------------------------------- protocol
@dataclass
class Audit:
    fits: list = field(default_factory=list)

    def log(self, **row):
        if set(row["fit_scope"]) & set(row["query_scope"]):
            raise AssertionError(f"fit/query overlap {row}")
        self.fits.append(row)


def run_arm(ds, data, labels, fold, arm, audit, penalties=PENALTIES):
    """Rows (rotation, tool, arm, mae, penalty) + per-event predictions for every validation tool."""
    rows = []
    for r, rot in enumerate(fold["inner"]):
        train, val = rot["train"], rot["validation"]
        if set(train) & set(val) or set(train + val) != set(fold["train"]):
            raise ValueError("Scope overlap in grouped source rotation")
        if arm == "constant":
            mean = np.mean([labelled(data[u], labels[u])[1].mean() for u in train])
            audit.log(ds=ds, rotation=r, arm=arm, phase="refit", fit_scope=train, query_scope=val, ctx_scope=[])
            for u in val:
                idx, y = labelled(data[u], labels[u])
                rows.append(dict(rotation=r, tool=u, arm=arm, penalty=None, mae=float(np.mean(abs(mean - y))),
                                 pred=np.full(len(y), mean).tolist(), true=y.tolist(),
                                 op=data[u].operation[idx].tolist()))
            continue
        tune = tuning_tools(ds, r, train)
        core = sorted(set(train) - set(tune))
        cctx = context({u: data[u] for u in core}, ARMS[arm])
        choices = []
        for p in penalties:
            m = fit_arm(data, labels, core, arm, p, cctx)
            audit.log(ds=ds, rotation=r, arm=arm, phase="tuning", penalty=p, fit_scope=core, query_scope=tune,
                      ctx_scope=cctx["fit_tools"])
            score = np.mean([np.mean(abs(predict_s(m, data[u], arm, cctx)[labelled(data[u], labels[u])[0]]
                                         - labelled(data[u], labels[u])[1])) for u in tune])
            choices.append((float(score), p))
        p = min(choices)[1]
        ctx = context({u: data[u] for u in train}, ARMS[arm])
        m = fit_arm(data, labels, train, arm, p, ctx)
        audit.log(ds=ds, rotation=r, arm=arm, phase="refit", penalty=p, fit_scope=train, query_scope=val,
                  ctx_scope=ctx["fit_tools"])
        for u in val:
            idx, y = labelled(data[u], labels[u])
            pred = predict_s(m, data[u], arm, ctx)[idx]
            rows.append(dict(rotation=r, tool=u, arm=arm, penalty=p, mae=float(np.mean(abs(pred - y))),
                             pred=pred.tolist(), true=y.tolist(), op=data[u].operation[idx].tolist()))
    return rows


def per_tool(rows):
    """Equal-tool view: each tool's MAE averaged over the rotations where it was validated."""
    out = {}
    for r in rows:
        out.setdefault(r["tool"], []).append(r["mae"])
    return {u: float(np.mean(v)) for u, v in sorted(out.items())}


def equal_tool(rows):
    return float(np.mean(list(per_tool(rows).values())))


def paired_delta(rows, ref_rows, n=1000, seed=0):
    a, b = per_tool(rows), per_tool(ref_rows)
    tools = sorted(a)
    d = np.array([a[u] - b[u] for u in tools])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return dict(delta=float(d.mean()), lo=float(np.quantile(boots, .025)), hi=float(np.quantile(boots, .975)),
                wins=int((d < 0).sum()), tools=len(d))
