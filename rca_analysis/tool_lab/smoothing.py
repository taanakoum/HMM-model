"""Monotone smoothing of noisy wear readings and threshold crossing (LABEL_REGISTRATION.md 10.2).

All methods return the smoothed wear at the reading times; the crossing time of level W is the first time
the smoothed curve reaches W, linearly interpolated between readings (None if never reached = censored).
`pav` is an independent, hand-written pool-adjacent-violators isotonic fit used to cross-check sklearn.
"""

import numpy as np

C_GRID = (0.5, 0.75, 1.0, 1.5, 2.0)
TREF = 1000.0


def pav(y):
    """Least-squares non-decreasing fit (pool adjacent violators), equal weights."""
    vals, cnts = [], []
    for v in np.asarray(y, float):
        vals.append(v)
        cnts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            n = cnts[-2] + cnts[-1]
            vals[-2] = (vals[-2] * cnts[-2] + vals[-1] * cnts[-1]) / n
            cnts[-2] = n
            vals.pop()
            cnts.pop()
    return np.repeat(vals, cnts)


def iso(t, y):
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(increasing=True).fit_transform(t, y)


def med3(y):
    y = np.asarray(y, float)
    if len(y) < 3:
        return y.copy()
    m = y.copy()
    m[1:-1] = np.median(np.stack([y[:-2], y[1:-1], y[2:]]), axis=0)
    return m


def iso_med3(t, y):
    return iso(t, med3(y))


def power(t, y):
    """Per-tool w = a + b (t / TREF)^c, b >= 0, c from C_GRID by least squares."""
    best = None
    for c in C_GRID:
        x = (np.asarray(t) / TREF) ** c
        X = np.column_stack((np.ones_like(x), x))
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        if coef[1] < 0:  # constrain b >= 0: best constant
            coef = np.array([np.mean(y), 0.0])
        sse = np.sum((y - X @ coef) ** 2)
        if best is None or sse < best[0]:
            best = (sse, X @ coef)
    return best[1]


METHODS = {"iso": iso, "iso-med3": iso_med3, "power": power}


def crossing(t, fit, w):
    hit = np.flatnonzero(fit >= w)
    if not len(hit):
        return None
    i = hit[0]
    if i == 0 or fit[i] == fit[i - 1]:
        return float(t[i])
    return float(t[i - 1] + (w - fit[i - 1]) * (t[i] - t[i - 1]) / (fit[i] - fit[i - 1]))


def endpoint(t, y, w, method="iso"):
    t, y = np.asarray(t, float), np.asarray(y, float)
    o = np.argsort(t, kind="stable")
    t, y = t[o], y[o]
    return crossing(t, METHODS[method](t, y), w)


def subsample_sd(t, y, w, method, reps=200, drop=0.2, seed=0):
    """SD of the crossing time when a random 20 % of readings are deleted (label reliability)."""
    rng = np.random.default_rng(seed)
    n = len(t)
    vals = []
    for _ in range(reps):
        keep = np.sort(rng.choice(n, size=max(3, int(round(n * (1 - drop)))), replace=False))
        e = endpoint(np.asarray(t)[keep], np.asarray(y)[keep], w, method)
        if e is not None:
            vals.append(e)
    return float(np.std(vals)) if len(vals) >= 2 else float("nan"), len(vals)
