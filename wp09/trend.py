"""Causal force-trend features (RCA IT-005): per event, only from the force readings visible at or before it.

The model sees the latest and previous capture of each modality plus their age, and the clock; it never sees how a
descriptor changed over the last few operations. These features summarise that history: smoothed levels, causal
slopes, variability / change-point scores and cumulative usage, on six key force descriptors (log RMS and log 95%
quantile of |force| on each axis, wp02.features.physical_features indices 1 and 3). No labels are involved.

Causality contract (tests/unit/test_trend_features.py): row i depends only on rows j <= i (capture order) that carry
a visible force reading; changing or removing any later reading leaves row i unchanged. Under an outage view the
caller passes that view's visibility mask, so the window only sees what the view shows.
"""
import numpy as np

KEY = ((0, 1), (1, 1), (2, 1), (0, 3), (1, 3), (2, 3))  # (axis, descriptor index): log RMS, log q95 per axis
KEY_NAMES = tuple(f"{d}_{'xyz'[a]}" for a, d in ((a, {1: "lrms", 3: "lq95"}[i]) for a, i in KEY))
WINDOW = 5  # readings in the slope / variability window
HALF_LIVES = (2.0, 5.0, 10.0)  # EWMA half-lives in readings
SPREAD_FLOOR = 0.05  # log units: floor of the window spread in the change-point score
NAMES = (
    tuple(f"{n}_{k}" for n in KEY_NAMES for k in ("ewma5", "slope", "gap2_10", "zchange"))
    + ("log1p_readings", "log1p_energy", "max_lrms_so_far", "window_fill", "window_span_100s", "short_window")
)


def trend_features(tau, absolute, visible):
    """tau [n] capture times in s (nondecreasing), absolute [n,3,8] descriptors, visible [n] bool.

    Returns float64 [n, len(NAMES)]. Readings with a non-finite key value are treated as not visible.
    Before the first reading every value is 0 and short_window is 1.
    """
    tau = np.asarray(tau, dtype=np.float64)
    absolute = np.asarray(absolute, dtype=np.float64)
    visible = np.asarray(visible, dtype=bool)
    n = len(tau)
    if absolute.shape != (n, 3, 8) or visible.shape != (n,):
        raise ValueError("Expected tau [n], absolute [n,3,8], visible [n]")
    if n and (np.diff(tau) < 0).any():
        raise ValueError("Events must be in capture order")
    key = np.stack([absolute[:, a, d] for a, d in KEY], axis=1)  # [n, 6]
    ok = visible & np.isfinite(key).all(axis=1)
    alphas = [1 - 0.5 ** (1 / h) for h in HALF_LIVES]
    out = np.zeros((n, len(NAMES)))
    ewma = [None] * len(alphas)
    seen_t, seen_v = [], []
    energy, max_lrms = 0.0, None
    for i in range(n):
        if ok[i]:
            v = key[i]
            for j, a in enumerate(alphas):
                ewma[j] = v.copy() if ewma[j] is None else (1 - a) * ewma[j] + a * v
            seen_t.append(tau[i])
            seen_v.append(v)
            energy += float(np.exp(v[:3]).mean())
            m = float(v[:3].mean())
            max_lrms = m if max_lrms is None else max(max_lrms, m)
        if not seen_v:
            out[i, -1] = 1.0
            continue
        wt = np.array(seen_t[-WINDOW:])
        wv = np.array(seen_v[-WINDOW:])
        short = len(wt) < 2
        if short:
            slope = np.zeros(len(KEY))
            z = np.zeros(len(KEY))
        else:
            x = (wt - wt.mean()) / 100.0
            sxx = float((x * x).sum())
            slope = (x[:, None] * (wv - wv.mean(0))).sum(0) / sxx if sxx > 0 else np.zeros(len(KEY))
            z = (wv[-1] - wv.mean(0)) / np.maximum(wv.std(0), SPREAD_FLOOR)
        block = np.stack([ewma[1], slope, ewma[0] - ewma[2], z], axis=1).reshape(-1)  # key-major, 4 per key
        out[i, : len(block)] = block
        out[i, len(block):] = (
            np.log1p(len(seen_v)),
            np.log1p(energy),
            max_lrms,
            len(wt) / WINDOW,
            (tau[i] - wt[0]) / 100.0,
            float(short),
        )
    return out
