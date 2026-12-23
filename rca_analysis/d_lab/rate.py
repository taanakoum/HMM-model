"""D04: empirical-Bayes wear-rate line on cross-fitted predicted wear (spec section 7.2).

x_j = [1, tau_j / 1000];  V_i = (V0^-1 + sum w_j x_j x_j^T)^-1,  b_i = V_i (V0^-1 b0 + sum w_j x_j W_hat_j)
w_j = 1 / (sd_j^2 + floor^2) / VIF_m  (VIF = (1 + rho) / (1 - rho) from the modality's OOF residual autocorrelation:
correlated readout errors would otherwise make the posterior overconfident).
Population b0, V0 from fit tools' OOF streams (per-tool weighted line, mean and covariance, regularised).
Causality: the query of pass i uses observations of passes < i and the force of pass i (never photo i).
"""

import numpy as np

from .common import C_LOG, H_UM

SD_FLOOR = 3.0          # um, observation floor
SLOPE_FLOOR = 5.0       # um/ks (= 0.005 um/s, spec)
V0_FLOOR = np.diag([25.0, 4.0])


def _x(tau):
    return np.array([1.0, tau / 1000.0])


def visible(obs, i):
    return [o for o in obs if o["i"] < i or (o["i"] == i and o["order"] == 0)]


def tool_line(obs, cal, endpoint=None):
    o = [q for q in obs if endpoint is None or q["tau"] <= endpoint]
    X = np.array([_x(q["tau"]) for q in o])
    W = np.array([q["W"] for q in o])
    w = np.array([1 / (q["sd"] ** 2 + SD_FLOOR ** 2) for q in o])
    A = X.T @ (w[:, None] * X) + 1e-6 * np.eye(2)
    return np.linalg.solve(A, X.T @ (w * W))


def population(streams, fit, cal, D):
    B = np.array([tool_line(streams[u], cal, D.T[u]["endpoint"]) for u in fit])
    return B.mean(0), np.cov(B.T, ddof=1) + V0_FLOOR, B


def posterior(obs_vis, cal, b0, V0, discount=True):
    P = np.linalg.inv(V0)
    A, c = P.copy(), P @ b0
    sw, sw2 = 0.0, 0.0
    for q in obs_vis:
        vif = (1 + cal[q["mod"]]["rho"]) / (1 - cal[q["mod"]]["rho"]) if discount else 1.0
        w = 1.0 / (q["sd"] ** 2 + SD_FLOOR ** 2) / vif
        x = _x(q["tau"])
        A += w * np.outer(x, x)
        c += w * x * q["W"]
        sw, sw2 = sw + w, sw2 + w * w
    V = np.linalg.inv(A)
    return V @ c, V, (sw ** 2 / sw2 if sw2 > 0 else 0.0)


def descriptors(obs, i, tau_q, cal, b0, V0):
    """The eight causal descriptors of section 7.2 at the query of pass i."""
    vis = visible(obs, i)
    b, V, ess = posterior(vis, cal, b0, V0)
    x = _x(tau_q)
    level, level_sd = float(x @ b), float(np.sqrt(x @ V @ x))
    cov_ls = float(x @ V[:, 1])
    if vis:
        last = vis[-1]
        bp, Vp, _ = posterior(vis[:-1], cal, b0, V0)
        xl = _x(last["tau"])
        innov = (last["W"] - xl @ bp) / np.sqrt(xl @ Vp @ xl + last["sd"] ** 2)
        age = tau_q - last["tau"]
    else:
        innov, age = 0.0, tau_q
    return np.array([level, level_sd, b[1], np.sqrt(V[1, 1]), cov_ls, innov, ess, age / 1000.0]), b, V


def rul_samples(b, V, tau_q, rng, n=4000):
    bs = rng.multivariate_normal(b, V, n)
    level = bs[:, 0] + bs[:, 1] * tau_q / 1000.0
    slope = np.maximum(bs[:, 1], SLOPE_FLOOR)
    return np.maximum(0.0, (H_UM - level) / slope) * 1000.0


def summarize(T, y=None):
    lt = np.log(T + C_LOG)
    m, s = lt.mean(), lt.std() + 1e-3
    out = dict(med=float(np.median(T)), mean=float(T.mean()), lo=float(np.quantile(T, 0.05)),
               hi=float(np.quantile(T, 0.95)), risk300=float(np.mean(T <= 300)), risk600=float(np.mean(T <= 600)),
               m=float(m), s=float(s))
    if y is not None:
        z = (np.log(y + C_LOG) - m) / s
        out["nll"] = float(0.5 * z * z + np.log(s * np.sqrt(2 * np.pi)) + np.log(y + C_LOG))
    return out


def point_rul(b, tau_q):
    level = b[0] + b[1] * tau_q / 1000.0
    return max(0.0, (H_UM - level) / max(b[1], SLOPE_FLOOR)) * 1000.0


def ols_line(vis):
    if len(vis) < 2:
        return None
    X = np.array([_x(q["tau"]) for q in vis])
    W = np.array([q["W"] for q in vis])
    if np.ptp(X[:, 1]) <= 0:
        return None
    return np.linalg.lstsq(X, W, rcond=None)[0]
