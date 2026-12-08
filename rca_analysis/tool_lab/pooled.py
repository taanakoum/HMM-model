"""Follow-up 3A: train one P-arm ridge on both datasets' training tools (registered in README.md).

Per inner rotation index r: each dataset builds its own P design (its own fit-tool fallback) and its own
standardisation on its own training tools; the rows are stacked with a dataset indicator (one intercept
per dataset); each dataset carries half the weight, split equally over its tools. The penalty is chosen
on each dataset's two hash-selected tuning tools by the mean of the two datasets' tuning MAEs. Scored per
dataset on that dataset's validation tools; metrics are never pooled.
"""

import numpy as np

from . import harness as H

DATASETS = ("nonastreda", "matwi")


def _design(d, ctx, sc, flag):
    x, f = H.design(d, "P", ctx)
    return np.hstack((sc.apply(x, f), np.full((len(d.ids), 1), flag)))


def _fit(blocks, targets, weights, penalty):
    X, y, w = np.vstack(blocks), np.concatenate(targets) / 100, np.concatenate(weights)
    xbar, ybar = w @ X, w @ y
    Xc = X - xbar
    coef = np.linalg.solve(Xc.T @ (w[:, None] * Xc) + penalty * np.eye(X.shape[1]), Xc.T @ (w * (y - ybar)))
    return coef, float(ybar - xbar @ coef)


def _prepare(data, labels, units):
    """Per-dataset context + scaler from `units` (dict ds -> tool list)."""
    prep = {}
    for k, ds in enumerate(DATASETS):
        ctx = H.context({u: data[ds][u] for u in units[ds]}, H.ARMS["P"])
        blocks = []
        for u in units[ds]:
            idx, _ = H.labelled(data[ds][u], labels[ds][u])
            blocks.append(H.design(data[ds][u], "P", ctx)[0][idx])
        prep[ds] = (ctx, H.Scaler.fit(blocks), float(k))
    return prep


def _train(data, labels, units, prep, penalty):
    blocks, targets, weights = [], [], []
    for ds in DATASETS:
        ctx, sc, flag = prep[ds]
        for u in units[ds]:
            idx, y = H.labelled(data[ds][u], labels[ds][u])
            blocks.append(_design(data[ds][u], ctx, sc, flag)[idx])
            targets.append(y)
            weights.append(np.full(len(y), 1 / (len(DATASETS) * len(units[ds]) * len(y))))
    return _fit(blocks, targets, weights, penalty)


def _predict(model, d, prep_ds):
    coef, b = model
    ctx, sc, flag = prep_ds
    return np.maximum(0, 100 * (b + _design(d, ctx, sc, flag) @ coef))


def run(data, labels, folds, audit=None, penalties=H.PENALTIES):
    """data/labels/folds: dicts keyed by dataset. Returns {ds: rows} in harness row format."""
    rows = {ds: [] for ds in DATASETS}
    for r in range(min(len(folds[ds]["inner"]) for ds in DATASETS)):
        rot = {ds: folds[ds]["inner"][r] for ds in DATASETS}
        tune = {ds: H.tuning_tools(ds, r, rot[ds]["train"]) for ds in DATASETS}
        core = {ds: sorted(set(rot[ds]["train"]) - set(tune[ds])) for ds in DATASETS}
        prep = _prepare(data, labels, core)
        choices = []
        for p in penalties:
            m = _train(data, labels, core, prep, p)
            score = np.mean([np.mean([np.mean(np.abs(_predict(m, data[ds][u], prep[ds])[H.labelled(data[ds][u], labels[ds][u])[0]]
                                                     - H.labelled(data[ds][u], labels[ds][u])[1])) for u in tune[ds]])
                             for ds in DATASETS])
            choices.append((float(score), p))
        p = min(choices)[1]
        train = {ds: rot[ds]["train"] for ds in DATASETS}
        prep = _prepare(data, labels, train)
        m = _train(data, labels, train, prep, p)
        for ds in DATASETS:
            if audit is not None:
                audit.log(ds=ds, rotation=r, arm="P-pooled", phase="refit", penalty=p, fit_scope=train[ds],
                          query_scope=rot[ds]["validation"], ctx_scope=sorted(prep[ds][0]["fit_tools"]))
            for u in rot[ds]["validation"]:
                idx, y = H.labelled(data[ds][u], labels[ds][u])
                pred = _predict(m, data[ds][u], prep[ds])[idx]
                rows[ds].append(dict(rotation=r, tool=u, arm="P-pooled", penalty=p, mae=float(np.mean(abs(pred - y))),
                                     pred=pred.tolist(), true=y.tolist(), op=data[ds][u].operation[idx].tolist()))
    return rows
