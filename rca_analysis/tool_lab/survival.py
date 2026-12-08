"""Framing B: residual-life Weibull AFT with right-censoring (LABEL_REGISTRATION.md 3).

log R = b0 + x.beta + sigma * eps, eps ~ standard minimum-Gumbel (so R is Weibull). Each pass of a training tool
is a landmark row: residual R = T_W - tau with event 1, or R > C - tau with event 0 for censored tools (they
contribute their survival term instead of being dropped). Tool-balanced weights (each tool total weight 1/T),
ridge on beta (not b0), analytic gradient, BFGS. Covariates: hierarchy._features (non-constant usage columns
+ 8 bank principal components, fitted on the training tools). Penalty: chosen on the two hash-selected tuning
tools by their tool-balanced censored negative log-likelihood (a proper score under censoring).
"""

import numpy as np
from scipy.optimize import minimize

from . import harness as H, hierarchy

PENALTIES = (0.01, 0.1, 1.0, 10.0)


def nll(theta, X, logr, event, w, penalty):
    k = X.shape[1]
    b0, beta, logs = theta[0], theta[1:k + 1], theta[k + 1]
    s = np.exp(logs)
    mu = b0 + X @ beta
    z = np.clip((logr - mu) / s, -50, 50)
    ez = np.exp(z)
    ll = np.where(event, -logs - logr + z - ez, -ez)
    dmu = np.where(event, (ez - 1) / s, ez / s)  # d ll / d mu
    dlogs = np.where(event, -1 - z * (1 - ez), z * ez)  # d ll / d log sigma
    f = -(w @ ll) + penalty * beta @ beta
    g = np.concatenate(([-(w @ dmu)], -(X.T @ (w * dmu)) + 2 * penalty * beta, [-(w @ dlogs)]))
    return f, g


def fit_aft(X, r, event, w, penalty):
    logr = np.log(np.maximum(r, 1e-6))
    theta0 = np.concatenate(([np.average(logr, weights=w)], np.zeros(X.shape[1]), [0.0]))
    # BFGS, not L-BFGS-B: scipy's compiled L-BFGS-B dies silently in the Windows p14-lab environment
    # (same DLL problem as scipy.linalg.sqrtm). The problem is small and smooth; BFGS reaches the same optimum.
    res = minimize(nll, theta0, args=(X, logr, event.astype(bool), w, penalty), jac=True, method="BFGS",
                   options=dict(maxiter=2000, gtol=1e-8))
    return res.x


def quantile(theta, X, p):
    k = X.shape[1]
    return np.exp(theta[0] + X @ theta[1:k + 1] + np.exp(theta[k + 1]) * np.log(-np.log(1 - p)))


def _rows(X, data, res, tools):
    xs, rs, evs, ws = [], [], [], []
    for u in tools:
        ids = [i for i, e in enumerate(data[u].ids) if e in res[u]]
        if not ids:
            continue
        xs.append(X[u][ids])
        rs.append([res[u][data[u].ids[i]][0] for i in ids])
        evs.append([res[u][data[u].ids[i]][1] for i in ids])
        ws.append(np.full(len(ids), 1 / len(ids)))
    n = len(xs)
    return np.vstack(xs), np.concatenate(rs), np.concatenate(evs).astype(bool), np.concatenate(ws) / n


def fit_rotation(ds, r, data, res, train):
    """Returns predict(tool) -> (median, q10, q90) arrays over that tool's passes."""
    tune = [u for u in H.tuning_tools(ds, r, train) if res.get(u)]
    core = sorted(set(train) - set(tune))
    Xc = hierarchy._features(data, core, train)
    scores = []
    for p in PENALTIES:
        th = fit_aft(*_rows(Xc, data, res, core), p)
        if tune:
            Xt, rt, et, wt = _rows(Xc, data, res, tune)
            scores.append((float(nll(th, Xt, np.log(np.maximum(rt, 1e-6)), et, wt, 0.0)[0]), p))
        else:
            scores.append((0.0, p))
    p = min(scores)[1]
    X = hierarchy._features(data, train, list(data))
    theta = fit_aft(*_rows(X, data, res, train), p)

    def predict(u):
        return quantile(theta, X[u], .5), quantile(theta, X[u], .1), quantile(theta, X[u], .9)
    return predict, p
