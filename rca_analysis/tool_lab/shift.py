"""Label-free shift diagnosis before any adaptation (alibi-detect's MMD test, implemented in numpy).

For each validation tool: kernel two-sample test between its early-life (operations <= 4) bank features
and the fit tools' early-life bank features, matched by operation index range (never across wear stages).
Unbiased MMD^2 with a Gaussian kernel, bandwidth = median pairwise distance of the fit-tool sample, and a
permutation p-value. Then: does the MMD of a tool track its probe error? A strong rank correlation points
to covariate shift (alignment / A1r / CORAL are the right lever); none points to concept shift (hierarchy,
few-shot). alibi-detect itself needs a TensorFlow/PyTorch backend for MMD, so this is the same statistic
without that dependency; tests check its size and power on synthetic data.
"""

import numpy as np
from scipy.stats import spearmanr

from wp02.probes import Scaler

Q = 4


def mmd2_unbiased(X, Y, sigma):
    Z = np.vstack((X, Y))
    sq = np.sum(Z ** 2, 1)
    K = np.exp(-np.maximum(sq[:, None] + sq[None] - 2 * Z @ Z.T, 0) / (2 * sigma ** 2))
    n, m = len(X), len(Y)
    kxx, kyy, kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    return ((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
            - 2 * kxy.mean())


def median_bandwidth(X):
    sq = np.sum(X ** 2, 1)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0))
    v = d[np.triu_indices(len(X), 1)]
    return float(np.median(v[v > 0])) if (v > 0).any() else 1.0


def mmd_test(X, Y, perms=500, seed=0, sigma=None):
    """Returns (MMD^2, permutation p-value). sigma from X (the reference) unless given."""
    sigma = sigma or median_bandwidth(X)
    stat = mmd2_unbiased(X, Y, sigma)
    Z, n = np.vstack((X, Y)), len(X)
    rng = np.random.default_rng(seed)
    null = np.empty(perms)
    for i in range(perms):
        p = rng.permutation(len(Z))
        null[i] = mmd2_unbiased(Z[p[:n]], Z[p[n:]], sigma)
    return float(stat), float((1 + (null >= stat).sum()) / (perms + 1))


def early_features(d):
    """Bank features (24 absolute + 12 joint) of the force events at operations <= Q."""
    keep = (d.operation <= Q) & d.force
    return np.column_stack((d.absolute.reshape(len(d.ids), 24), d.joint))[keep]


def standardise(fit_blocks, block):
    sc = Scaler.fit(fit_blocks)
    known = np.isfinite(block) & sc.supported
    return (np.where(known, block, sc.mean) - sc.mean) / sc.scale


def shift_table(ds, data, fold, probe_rows, perms=500):
    """One row per (rotation, validation tool): MMD^2, p, and that tool's probe MAE in the same rotation."""
    mae = {(r["rotation"], r["tool"]): r["mae"] for r in probe_rows}
    rows = []
    for r, rot in enumerate(fold["inner"]):
        fit = [early_features(data[u]) for u in rot["train"]]
        fit = [f for f in fit if len(f)]
        X = np.vstack([standardise(fit, f) for f in fit])
        for u in rot["validation"]:
            y = early_features(data[u])
            if len(y) < 2:
                rows.append(dict(rotation=r, tool=u, mmd2=None, p=None, n_target=len(y), mae=mae.get((r, u))))
                continue
            s, p = mmd_test(X, standardise(fit, y), perms=perms, seed=r)
            rows.append(dict(rotation=r, tool=u, mmd2=s, p=p, n_target=len(y), n_ref=len(X), mae=mae.get((r, u))))
    ok = [x for x in rows if x["mmd2"] is not None and x["mae"] is not None]
    rho, pval = (spearmanr([x["mmd2"] for x in ok], [x["mae"] for x in ok]) if len(ok) >= 4 else (np.nan, np.nan))
    return dict(rows=rows, spearman_rho=float(rho), spearman_p=float(pval), n=len(ok),
                shifted=int(sum(x["p"] < .05 for x in ok)))
