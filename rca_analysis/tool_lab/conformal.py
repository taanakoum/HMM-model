"""Per-group calibration (crepes Mondrian conformal regressors) vs one pooled scale.

Scores are absolute log1p residuals of the P-arm probe, so intervals are multiplicative, like the single
interval scale that wp09/train.py::calibration fits. Calibration residuals come from the fit tools only:
inside each rotation, every training tool is predicted by a ridge fitted on the other training tools
(leave-one-tool-out, same penalty), then the validation tools are covered.
  * pooled   - one split-conformal quantile over all calibration scores;
  * mondrian_op   - one quantile per operation-index tertile (edges from fit tools);
  * mondrian_pred - one quantile per tertile of the probe's own predicted RUL (the probe-level analogue of
                    conditioning on the HMM's filtered state; edges from the fit tools' LOTO predictions).
Reported per validation tool: coverage of the nominal 90 % interval and median relative width
(width / true RUL; the median, because true RUL goes to ~0 at the end of life).
The guarantee holds per category under exchangeability, not per unseen tool: with 8 / 13 tools, the
per-tool coverage is reported as measured, without a claim.
"""

import math

import numpy as np

from . import harness as H

ALPHA = 0.10


def conformal_quantile(scores, alpha=ALPHA):
    """Finite-sample split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest score (inf if n too small)."""
    s = np.sort(np.asarray(scores, float))
    k = math.ceil((len(s) + 1) * (1 - alpha) - 1e-9)  # guard: 100 * 0.9 == 90.00000000000001
    return float(s[k - 1]) if 1 <= k <= len(s) else float("inf")


def _loto_scores(data, labels, train, penalty):
    sc, ops, preds = [], [], []
    for u in train:
        rest = [v for v in train if v != u]
        ctx = H.context({v: data[v] for v in rest}, H.ARMS["P"])
        m = H.fit_arm(data, labels, rest, "P", penalty, ctx)
        idx, y = H.labelled(data[u], labels[u])
        pred = H.predict_s(m, data[u], "P", ctx)[idx]
        sc.append(np.abs(np.log1p(y) - np.log1p(pred)))
        ops.append(data[u].operation[idx])
        preds.append(pred)
    return np.concatenate(sc), np.concatenate(ops), np.concatenate(preds)


def bins_of(ops, edges):
    return np.searchsorted(edges, ops, side="right")


def run(ds, data, labels, fold, p_rows, alpha=ALPHA, audit=None):
    penalty = {r["rotation"]: r["penalty"] for r in p_rows}
    rows = []
    for r, rot in enumerate(fold["inner"]):
        train, val = rot["train"], rot["validation"]
        scores, ops, cal_pred = _loto_scores(data, labels, train, penalty[r])
        q_pool = conformal_quantile(scores, alpha)
        cats = {}  # name -> (edges, quantile per bin); both categories are known at forecast time
        for name, key in (("op", ops), ("pred", cal_pred)):
            edges = np.quantile(key, [1 / 3, 2 / 3])
            b = bins_of(key, edges)
            cats[name] = (edges, {k: conformal_quantile(scores[b == k], alpha) for k in np.unique(b)})
        ctx = H.context({u: data[u] for u in train}, H.ARMS["P"])
        m = H.fit_arm(data, labels, train, "P", penalty[r], ctx)
        if audit is not None:
            audit.log(ds=ds, rotation=r, arm="P+conformal", phase="calibrate", penalty=penalty[r],
                      fit_scope=train, query_scope=val, ctx_scope=ctx["fit_tools"])
        for u in val:
            idx, y = H.labelled(data[u], labels[u])
            pred = H.predict_s(m, data[u], "P", ctx)[idx]
            s = np.abs(np.log1p(y) - np.log1p(pred))
            row = dict(rotation=r, tool=u, n=len(y), q_pool=q_pool,
                       q_bins={n: {int(b): v for b, v in c[1].items()} for n, c in cats.items()})
            qs = dict(pooled=np.full(len(y), q_pool))
            for name, key in (("op", data[u].operation[idx]), ("pred", pred)):
                edges, qb = cats[name]
                qs["mondrian_" + name] = np.array([qb.get(b, q_pool) for b in bins_of(key, edges)])
            for name, q in qs.items():
                lo, hi = np.maximum(np.expm1(np.log1p(pred) - q), 0), np.expm1(np.log1p(pred) + q)
                row[f"cover_{name}"] = float(np.mean(s <= q))
                row[f"width_{name}"] = float(np.median((hi - lo) / np.maximum(y, 1)))  # median: y -> 0 near end
            rows.append(row)
    return rows


def crepes_check(scores, cal_bins, test_pred_log, test_bins, alpha=ALPHA):
    """Same intervals through crepes.ConformalRegressor (Mondrian): returns (ours, crepes) half-widths."""
    from crepes import ConformalRegressor

    cr = ConformalRegressor()
    cr.fit(residuals=scores, bins=cal_bins)
    iv = cr.predict_int(y_hat=test_pred_log, bins=test_bins, confidence=1 - alpha)
    ours = np.array([conformal_quantile(scores[cal_bins == b], alpha) for b in test_bins])
    return ours, (iv[:, 1] - iv[:, 0]) / 2
