"""Framing A: wear-state estimation + first-passage RUL to a wear threshold (LABEL_REGISTRATION.md 3).

Per inner rotation, from the training tools only:
  1. wear estimator   - tool-balanced ridge on the P design -> measured flank wear (penalty: wp02 tuning rule);
  2. de-attenuation   - meas ~ alpha + beta * est, fitted on leave-one-tool-out estimates of the training tools
                        (ridge shrinks estimates toward the mean; this restores the scale of the wear axis);
  3. time transform   - Lambda = (tau / 1000 s)^c, c from {0.5, 0.75, 1, 1.5, 2} by the training tools' per-tool linear fit;
  4. degradation prior- per-tool OLS lines w = a + mu * Lambda of measured wear -> N(m0, S0) over (a, mu);
                        observation noise (measured, and calibrated-estimate) around each tool's own line;
                        diffusion sigma_B^2 per unit Lambda from measured increments (net of reading noise).
For a validation tool at pass i (causal: passes <= i only), the (a, mu) posterior is the conjugate Gaussian update
with that tool's own observations: calibrated ESTIMATED wear (A-est, label-free) or past MEASURED wear (A-meas).
RUL draws: current level l = a + mu * Lambda_i; if l >= W -> 0; mu <= 0 -> horizon; else the Lambda-time to W is
inverse Gaussian (mean (W - l)/mu, shape (W - l)^2 / sigma_B^2), the first passage of a Wiener process with drift.
One fit answers every threshold W (threshold-agnostic). Model family: Wiener degradation with random drift and
Bayesian updating (Si, Wang, Hu & Zhou, EJOR 2011 review of statistical data-driven RUL).
"""

from dataclasses import dataclass

import numpy as np

from . import harness as H
from . import wear as WR

C_GRID = (0.5, 0.75, 1.0, 1.5, 2.0)
DRAWS = 400
TREF = 1000.0  # seconds; Lambda = (tau / TREF) ** c keeps the prior well scaled
Z_RIDGE = 1e-6


def _tuned_wear_model(ds, r, data, obs, train, arm="P"):
    tune = H.tuning_tools(ds, r, train)
    core = sorted(set(train) - set(tune))
    cctx = H.context({u: data[u] for u in core}, H.ARMS[arm])
    scores = []
    for p in H.PENALTIES:
        m = H.fit_arm(data, obs, core, arm, p, cctx)
        err = [np.mean(np.abs(H.predict_s(m, data[u], arm, cctx)[H.labelled(data[u], obs[u])[0]]
                              - H.labelled(data[u], obs[u])[1])) for u in tune]
        scores.append((float(np.mean(err)), p))
    p = min(scores)[1]
    ctx = H.context({u: data[u] for u in train}, H.ARMS[arm])
    return H.fit_arm(data, obs, train, arm, p, ctx), ctx, p


def _line(lam, w):
    X = np.column_stack((np.ones_like(lam), lam))
    coef, *_ = np.linalg.lstsq(X, w, rcond=None)
    return coef, w - X @ coef


@dataclass
class Fitted:
    model: object
    ctx: dict
    alpha: float
    beta: float
    c: float
    m0: np.ndarray
    S0: np.ndarray
    s_meas: float
    s_est: float
    sigma_b2: float
    horizon: float
    penalty: float
    arm: str = "P"

    def estimate(self, d):
        """Calibrated estimated wear at every pass (NaN where the pass has no force)."""
        raw = H.predict_s(self.model, d, self.arm, self.ctx)
        return np.where(d.force, self.alpha + self.beta * raw, np.nan)


def fit(ds, r, data, obs, train, lifetimes, arm="P"):
    model, ctx, p = _tuned_wear_model(ds, r, data, obs, train, arm)
    # de-attenuation on leave-one-tool-out estimates (training tools only)
    est, meas, wts, loto = [], [], [], {}
    for u in train:
        rest = [v for v in train if v != u]
        cx = H.context({v: data[v] for v in rest}, H.ARMS[arm])
        m = H.fit_arm(data, obs, rest, arm, p, cx)
        idx, y = H.labelled(data[u], obs[u])
        e = H.predict_s(m, data[u], arm, cx)[idx]
        keep = data[u].force[idx]
        loto[u] = (idx[keep], e[keep], y[keep])
        est.append(e[keep]), meas.append(y[keep]), wts.append(np.full(keep.sum(), 1 / max(keep.sum(), 1)))
    e, y, w = np.concatenate(est), np.concatenate(meas), np.concatenate(wts)
    eb, yb = w @ e / w.sum(), w @ y / w.sum()
    beta = float(w @ ((e - eb) * (y - yb)) / max(w @ (e - eb) ** 2, 1e-12))
    alpha = float(yb - beta * eb)
    # time transform: best per-tool linear fit of measured wear (tool-balanced relative SSE)
    series = {u: WR.series(data[u], obs[u]) for u in train}
    series = {u: s for u, s in series.items() if len(s[0]) >= 3}

    def sse(c):
        return np.mean([np.sum(_line((t / TREF) ** c, yv)[1] ** 2) / max(np.sum((yv - yv.mean()) ** 2), 1e-12)
                        for t, yv in series.values()])
    c = min(C_GRID, key=sse)
    lines, res_meas, res_est, inc, dlam = [], [], [], [], []
    for u, (t, yv) in series.items():
        lam = (t / TREF) ** c
        coef, res = _line(lam, yv)
        lines.append(coef)
        res_meas.append(res)
        dl = np.diff(lam)
        inc.append(np.diff(yv) - coef[1] * dl)
        dlam.append(dl)
        if u in loto and len(loto[u][0]) >= 3:
            idx, ev, _ = loto[u]
            _, re = _line((data[u].tau[idx] / TREF) ** c, alpha + beta * ev)
            res_est.append(re)
    L = np.array(lines)
    m0 = L.mean(0)
    S0 = np.cov(L, rowvar=False) + Z_RIDGE * np.eye(2)
    s_meas = float(np.sqrt(np.mean(np.concatenate(res_meas) ** 2)))
    s_est = float(np.sqrt(np.mean(np.concatenate(res_est) ** 2))) if res_est else s_meas
    inc, dlam = np.concatenate(inc), np.concatenate(dlam)
    sigma_b2 = float(max((np.sum(inc ** 2) - 2 * s_meas ** 2 * len(inc)) / max(dlam.sum(), 1e-12), 0.0))
    return Fitted(model, ctx, alpha, beta, c, m0, S0, s_meas, s_est, sigma_b2, 3 * max(lifetimes), p, arm)


def posterior(f, lam, w, noise):
    """Conjugate update of (a, mu) with observations w at transformed times lam."""
    P0 = np.linalg.inv(f.S0)
    if len(lam) == 0:
        return f.m0.copy(), f.S0.copy()
    X = np.column_stack((np.ones_like(lam), lam))
    P = P0 + X.T @ X / noise ** 2
    cov = np.linalg.inv(P)
    return cov @ (P0 @ f.m0 + X.T @ w / noise ** 2), cov


def rul_draws(f, mean, cov, tau_now, thresholds, rng):
    """{W: (median, q10, q90)} of RUL in seconds at time tau_now."""
    ab = rng.multivariate_normal(mean, (cov + cov.T) / 2, size=DRAWS, check_valid="ignore")
    lam_now = (tau_now / TREF) ** f.c
    level = ab[:, 0] + ab[:, 1] * lam_now
    out = {}
    for W in thresholds:
        rul = np.full(DRAWS, f.horizon)
        gap = W - level
        done = gap <= 0
        go = (~done) & (ab[:, 1] > 0)
        dl = gap[go] / ab[:, 1][go]
        if f.sigma_b2 > 0:
            dl = rng.wald(dl, gap[go] ** 2 / f.sigma_b2)
        rul[go] = np.minimum(TREF * (lam_now + dl) ** (1 / f.c) - tau_now, f.horizon)
        rul[done] = 0.0
        out[W] = (float(np.median(rul)), float(np.quantile(rul, .1)), float(np.quantile(rul, .9)))
    return out


def predict_tool(f, d, obs_u, thresholds, mode, seed=0):
    """Per pass i of tool d: {W: (median, q10, q90)} using passes <= i only. mode: 'est' or 'meas'."""
    rng = np.random.default_rng(seed)
    if mode == "est":
        w_all = f.estimate(d)
        noise = f.s_est
    else:
        w_all = np.array([obs_u.get(e, np.nan) for e in d.ids])
        noise = f.s_meas
    lam_all = (d.tau / TREF) ** f.c
    out = []
    for i in range(len(d.ids)):
        keep = np.isfinite(w_all[:i + 1])
        mean, cov = posterior(f, lam_all[:i + 1][keep], w_all[:i + 1][keep], noise)
        out.append(rul_draws(f, mean, cov, float(d.tau[i]), thresholds, rng))
    return out
