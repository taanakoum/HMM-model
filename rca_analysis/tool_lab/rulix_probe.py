"""Follow-up 3B: RULix as a zero-training first-passage baseline (registered in README.md; descriptive).

RULix (Apache-2.0, github.com/FelixSaretzky/RULix): a synthetically pretrained xLSTM whose fit() trains no
weights; it calibrates sensor scaling, failure level, time per step and healthy-phase lifetimes from
run-to-failure units, then predicts a median RUL (and 10-90 % interval) by simulating 256 first-passage
paths. Per inner rotation, the training tools are the calibration units; the validation tools are
predicted. One step per pass end; 30 channels = the bank's 24 per-axis values + 6 cross-axis values
(3 correlations, 3 log RMS ratios). NaN -> training-tool mean (never filled from later passes).
Assumes constant load and equal steps (MATWI has neither).
"""

import numpy as np

from . import harness as H

CHANNELS = 30


def channels(d):
    return np.column_stack((d.absolute.reshape(len(d.ids), 24), d.joint[:, :6]))


def unit(d, lab, mean):
    """Rows up to the last labelled event (a run-to-failure unit), NaN replaced by the training mean."""
    x = channels(d)
    x = np.where(np.isfinite(x), x, mean)
    idx, y = H.labelled(d, lab)
    return x, idx, y


def run(ds, data, labels, fold, device="cpu", audit=None):
    from rulix import RULix

    rows = []
    for r, rot in enumerate(fold["inner"]):
        train, val = rot["train"], rot["validation"]
        stack = np.vstack([channels(data[u]) for u in train])
        mean = np.nanmean(np.where(np.isfinite(stack), stack, np.nan), axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        X, Y = [], []
        for u in train:
            x, idx, y = unit(data[u], labels[u], mean)
            # calibration units: the labelled pass ends, in order, with their RUL in seconds
            X.append(x[idx].astype(np.float32))
            Y.append(y.astype(np.float32))
        model = RULix(device=device).fit(X, Y)
        if audit is not None:
            audit.log(ds=ds, rotation=r, arm="RULix", phase="calibrate", fit_scope=train, query_scope=val,
                      ctx_scope=train)
        for u in val:
            x, idx, y = unit(data[u], labels[u], mean)
            pred = np.asarray(model.predict([x[idx].astype(np.float32)])[0]["rul"], float)
            pred = np.maximum(pred, 0)
            rows.append(dict(rotation=r, tool=u, arm="RULix", penalty=None, mae=float(np.mean(np.abs(pred - y))),
                             pred=pred.tolist(), true=y.tolist(), op=data[u].operation[idx].tolist()))
    return rows
