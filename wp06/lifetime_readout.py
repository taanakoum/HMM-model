"""Conditional remaining-time readout for a frozen WP06 development forecast."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtri_exp


@dataclass(frozen=True)
class LifetimeReadout:
    location: float
    slope: float
    sigma: float

    def terms(self, elapsed, neural_mean):
        t, m = np.broadcast_arrays(
            np.asarray(elapsed, float), np.asarray(neural_mean, float)
        )
        if not (
            np.isfinite(t).all()
            and np.isfinite(m).all()
            and (t >= 0).all()
            and (m > 0).all()
        ):
            raise ValueError(
                "Expected finite nonnegative elapsed time and positive neural mean"
            )
        mu = self.location + self.slope * np.log(m / 300)
        log_t = np.full_like(t, -np.inf)
        np.log(t, out=log_t, where=t > 0)
        return t, mu, log_t, log_ndtr((mu - log_t) / self.sigma)

    def forecast(self, elapsed, neural_mean, levels=(0.05, 0.95)):
        t, mu, log_t, log_survival = self.terms(elapsed, neural_mean)
        # E[T | T>t] minus elapsed exposure. expm1 avoids subtracting close times.
        log_mean = (
            mu
            + self.sigma**2 / 2
            + log_ndtr((mu + self.sigma**2 - log_t) / self.sigma)
            - log_survival
        )

        def remaining(log_total):
            return np.exp(log_total) * -np.expm1(np.minimum(log_t - log_total, 0))

        bounds = []
        for p in levels:
            if not 0 < p < 1:
                raise ValueError("Quantile level must be inside (0,1)")
            bounds.append(
                remaining(mu - self.sigma * ndtri_exp(np.log1p(-p) + log_survival))
            )
        return remaining(log_mean), *bounds

    def pit(self, elapsed, neural_mean, observed):
        t, mu, _, ls = self.terms(elapsed, neural_mean)
        return -np.expm1(log_ndtr((mu - np.log(t + observed)) / self.sigma) - ls)


def fit(rows, force):
    t, m, y, w = stack(rows)
    x = np.log(m / 300) if force else np.zeros_like(m)
    total = np.log(t + y)
    logt = np.log(t)

    def loss(p):
        a, b, logs = p
        sigma = np.exp(logs)
        mu = a + b * x
        return (
            np.dot(
                w,
                logs
                + 0.5 * ((total - mu) / sigma) ** 2
                + log_ndtr((mu - logt) / sigma),
            )
            + 0.05 * b * b
        )

    result = minimize(
        loss,
        [np.dot(w, total), 0, np.log(0.6)],
        method="L-BFGS-B",
        bounds=[(None, None), (-4, 4) if force else (0, 0), (np.log(0.05), np.log(3))],
    )
    if not result.success or not np.isfinite(result.fun):
        raise ArithmeticError(result.message)
    a, b, ls = result.x
    return LifetimeReadout(float(a), float(b), float(np.exp(ls)))


def stack(rows):
    if not rows:
        raise ValueError("Empty training scope")
    matrices = list(rows.values())
    data = np.concatenate(matrices)
    weights = np.concatenate(
        [np.full(len(x), 1 / (len(x) * len(matrices))) for x in matrices]
    )
    if not np.isfinite(data).all() or (data <= 0).any():
        raise ValueError(
            "Fit requires positive finite exposure, forecast, and observed RUL"
        )
    return *data.T, weights


def calibrated_fit(rows, force):
    scored, scopes = [], []
    for unit, mat in rows.items():
        peers = {k: v for k, v in rows.items() if k != unit}
        model = fit(peers, force)
        scored.append(model.pit(*mat.T))
        scopes.append(dict(calibration=unit, fit=list(peers)))
    pits = np.concatenate(scored)
    weights = np.concatenate(
        [np.full(len(x), 1 / (len(x) * len(scored))) for x in scored]
    )
    order = np.argsort(pits)
    levels = np.interp(
        [0.05, 0.95], np.cumsum(weights[order]) - 0.5 * weights[order], pits[order]
    )
    eps = np.finfo(float).eps
    return dict(
        parameters=asdict(fit(rows, force)),
        levels=np.clip(levels, eps, 1 - eps).tolist(),
        fit=list(rows),
        calibration=scopes,
    )


def predict(artifact, elapsed, neural_mean):
    return LifetimeReadout(**artifact["parameters"]).forecast(
        elapsed, neural_mean, artifact["levels"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Apply the real-development force-descriptor readout to a matching WP06 forecast (seconds)"
    )
    parser.add_argument("artifact", type=Path)
    parser.add_argument("dataset", choices=("matwi", "nonastreda"))
    parser.add_argument("elapsed", type=float)
    parser.add_argument("neural_mean", type=float)
    args = parser.parse_args()
    record = json.loads(args.artifact.read_bytes())["refits"][args.dataset]["force"]
    mean, lo, hi = predict(record, args.elapsed, args.neural_mean)
    print(json.dumps(dict(mean_s=float(mean), empirical90_s=[float(lo), float(hi)])))
