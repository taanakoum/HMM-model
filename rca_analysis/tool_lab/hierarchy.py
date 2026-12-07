"""Hierarchical baseline: how much of the error is tool-level? (PyMC via Bambi, with a REML cross-check.)

Model: log RUL ~ usage + 8 bank principal components + (1 | tool).
  * sigma_b (between-tool intercept SD) vs sigma_e (residual SD). sigma_b dominating means no pooled
    feature model can reach good unseen-tool accuracy: prefix adaptation / few-shot is the main story.
    sigma_b small means the features are the problem.
  * Per rotation, zero-shot = population prediction; few-shot = partial pooling after the first k labelled
    pass ends of the held-out tool: b_hat = sum(resid) / (k + sigma_e^2 / sigma_b^2) (the closed-form
    posterior mean of the random intercept, i.e. the Bayesian version of wp09/fewshot.py's log-bias),
    compared with no pooling (plain mean residual) on the same later events.
Many correlated windows of one tool are not independent units: tool is the grouping level, results are per
tool, and with 8 / 13 tools the variance estimates are descriptive. Principal components are fitted on the
fit tools only; the bank reference uses the fit-tool fallback.
"""

import warnings

import numpy as np

from . import harness as H

N_PC = 8
SHOTS = (3, 5, 10)


def _features(data, fit_tools, tools):
    ctx = H.context({u: data[u] for u in fit_tools}, H.ARMS["P"])
    raw = {u: H.design(data[u], "P", ctx)[0] for u in tools}
    sc = H.Scaler.fit([raw[u] for u in fit_tools])
    k = len(sc.mean)
    z = {u: sc.apply(raw[u], np.empty((len(raw[u]), 0)))[:, :k] for u in tools}
    usage, bank = slice(0, 4), slice(4, k)
    F = np.vstack([z[u][:, bank] for u in fit_tools])
    _, _, vt = np.linalg.svd(F - F.mean(0), full_matrices=False)
    pcs = vt[:N_PC].T
    keep = [j for j in range(4) if np.nanstd(np.concatenate([z[u][:, j] for u in fit_tools])) > 1e-9]
    return {u: np.column_stack((z[u][:, usage][:, keep], (z[u][:, bank] - F.mean(0)) @ pcs)) for u in tools}


def _stack(X, data, labels, tools):
    xs, ys, gs = [], [], []
    for u in tools:
        idx, y = H.labelled(data[u], labels[u])
        xs.append(X[u][idx])
        ys.append(np.log(y))
        gs += [u] * len(y)
    return np.vstack(xs), np.concatenate(ys), np.asarray(gs)


def reml(X, y, groups):
    import statsmodels.api as sm

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.MixedLM(y, sm.add_constant(X, has_constant="add"), groups=groups).fit(reml=True)
    s_b2 = float(np.asarray(fit.cov_re).ravel()[0])
    return dict(beta=np.asarray(fit.fe_params), sigma_b=float(np.sqrt(max(s_b2, 0))),
                sigma_e=float(np.sqrt(fit.scale)))


def bambi_variance(X, y, groups, draws=500, seed=0):
    import bambi as bmb
    import pandas as pd

    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])]).assign(y=y, tool=groups)
    model = bmb.Model("y ~ " + " + ".join(df.columns[:-2]) + " + (1|tool)", df)
    idata = model.fit(draws=draws, tune=draws, chains=2, random_seed=seed, progressbar=False)
    post = idata.posterior
    sb = post["1|tool_sigma"].values.ravel()
    se = post["sigma"].values.ravel()
    return dict(sigma_b=float(np.median(sb)), sigma_b_90=[float(np.quantile(sb, .05)), float(np.quantile(sb, .95))],
                sigma_e=float(np.median(se)), icc=float(np.median(sb ** 2 / (sb ** 2 + se ** 2))))


def run(ds, data, labels, fold, use_bambi=False):
    tools = fold["train"]
    X = _features(data, tools, tools)  # descriptive decomposition over the outer-training tools only
    Xa, ya, ga = _stack(X, data, labels, tools)
    whole = reml(Xa, ya, ga)
    out = dict(variance=dict(sigma_b=whole["sigma_b"], sigma_e=whole["sigma_e"],
                             icc=whole["sigma_b"] ** 2 / (whole["sigma_b"] ** 2 + whole["sigma_e"] ** 2),
                             tools=len(tools), rows=len(ya)))
    if use_bambi:
        out["bambi"] = bambi_variance(Xa, ya, ga)
    rows = []
    for r, rot in enumerate(fold["inner"]):
        train, val = rot["train"], rot["validation"]
        Xr = _features(data, train, train + val)
        m = reml(*_stack(Xr, data, labels, train))
        shrink = m["sigma_e"] ** 2 / max(m["sigma_b"] ** 2, 1e-12)
        for u in val:
            idx, y = H.labelled(data[u], labels[u])
            order = np.argsort(data[u].operation[idx], kind="stable")
            x, y = Xr[u][idx][order], y[order]
            mu = m["beta"][0] + x @ m["beta"][1:]
            row = dict(rotation=r, tool=u, zero_shot=float(np.mean(abs(np.exp(mu) - y))))
            for k in SHOTS:
                if len(y) <= k + 1:
                    continue
                resid = np.log(y[:k]) - mu[:k]
                q = slice(k, None)
                for name, b in (("pooled", resid.sum() / (k + shrink)), ("nopool", resid.mean())):
                    row[f"k{k}_{name}"] = float(np.mean(abs(np.exp(mu[q] + b) - y[q])))
                row[f"k{k}_zero"] = float(np.mean(abs(np.exp(mu[q]) - y[q])))
            rows.append(row)
    out["rows"] = rows
    return out
