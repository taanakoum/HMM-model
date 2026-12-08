"""Compact force descriptors computed on the same trailing 8.192 s window as the wp02 bank.

* catch24   - pycatch22 (catch22 + mean + SD) per axis. catch22 z-scores each series internally, so the
              level/spread information lives only in the two catch24 extras and in the wp02 bank.
* spectral  - the short TSFEL-style list: spectral centroid, 85 % roll-off and median frequency per axis,
              inside 0-500 Hz (Nonastreda's 1 kHz rate), normalised by 500 Hz. Computed directly with
              scipy (same Welch settings as wp02.features) instead of the full TSFEL extractor.
* cross     - extra cross-axis structure: per axis pair the peak |normalised cross-correlation| within
              +-50 ms and its lag, and the mean magnitude-squared coherence in 0-50 / 50-150 / 150-500 Hz;
              plus the direction of the mean force vector (cos/sin azimuth, elevation).

Unknown stays unknown: an axis with < 32 finite samples, a flat axis or a too-short contiguous run gives
NaN, never a filler value (the probe adds a validity flag per column).
"""

import numpy as np
from scipy.signal import coherence, welch

MIN_SAMPLES = 32
BAND_HZ = 500.0
SPAN = 0.256  # Welch segment, seconds (wp02.features)
LAG_S = 0.050
CATCH24_NAMES = None  # filled on first call


def _longest_run(good, t, fs):
    """Longest contiguous (no gap, no NaN) index run, as (start, stop)."""
    dt = np.diff(t)
    contiguous = (dt > 0) & (np.abs(dt - 1 / fs) <= max(2e-6, .05 / fs))
    connected = contiguous & good[:-1] & good[1:]
    starts = np.flatnonzero(good & ~np.r_[False, connected])
    stops = np.flatnonzero(good & ~np.r_[connected, False]) + 1
    if not len(starts):
        return 0, 0
    k = int(np.argmax(stops - starts))
    return int(starts[k]), int(stops[k])


def catch24(x):
    """(3, 24) catch24 values per axis on the finite samples of each axis."""
    global CATCH24_NAMES
    import pycatch22

    out = np.full((3, 24), np.nan)
    for c in range(3):
        v = np.asarray(x[:, c], float)
        v = v[np.isfinite(v)]
        if len(v) < MIN_SAMPLES or v.std() <= 1e-9:
            continue
        r = pycatch22.catch22_all(v.tolist(), catch24=True)
        CATCH24_NAMES = CATCH24_NAMES or list(r["names"])
        vals = np.asarray(r["values"], float)
        out[c] = np.where(np.isfinite(vals), vals, np.nan)
    return out


def spectral(x, t, fs):
    """(3, 3): centroid, 85 % roll-off, median frequency (fraction of 500 Hz) per axis."""
    out = np.full((3, 3), np.nan)
    n = round(SPAN * fs)
    for c in range(3):
        lo, hi = _longest_run(np.isfinite(x[:, c]) & np.isfinite(t), t, fs)
        if n < 2 or hi - lo < n:
            continue
        f, p = welch(x[lo:hi, c], fs=fs, window="hann", nperseg=n, noverlap=n // 2, nfft=n,
                     detrend="constant", scaling="density")
        band = f <= BAND_HZ
        f, p = f[band], p[band]
        if len(f) < 2 or p.sum() <= 0:
            continue
        cdf = np.cumsum(p) / p.sum()
        out[c] = (np.sum(f * p) / p.sum() / BAND_HZ,
                  f[np.searchsorted(cdf, .85)] / BAND_HZ,
                  f[np.searchsorted(cdf, .5)] / BAND_HZ)
    return out


def cross_axis(x, t, fs):
    """(18,): 3 pairs x (peak |xcorr|, lag s, coherence 0-50, 50-150, 150-500 Hz) + 3 direction values."""
    out = np.full(18, np.nan)
    n = round(SPAN * fs)
    lag = max(1, round(LAG_S * fs))
    for j, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        good = np.isfinite(x[:, a]) & np.isfinite(x[:, b]) & np.isfinite(t)
        lo, hi = _longest_run(good, t, fs)
        if hi - lo < max(n, MIN_SAMPLES, 4 * lag):
            continue
        va = x[lo:hi, a] - x[lo:hi, a].mean()
        vb = x[lo:hi, b] - x[lo:hi, b].mean()
        sa, sb = va.std(), vb.std()
        if min(sa, sb) <= 1e-9:
            continue
        m = len(va)
        lags = np.arange(-lag, lag + 1)
        # Pearson correlation of the overlapping parts at each lag (Fy shifted by k samples vs Fx)
        r = np.array([np.corrcoef(va[max(0, -k):m - max(0, k)], vb[max(0, k):m - max(0, -k)])[0, 1]
                      for k in lags])
        k = int(np.argmax(np.abs(r)))
        f, coh = coherence(va, vb, fs=fs, window="hann", nperseg=n, noverlap=n // 2, nfft=n)
        bands = [(f >= lo_) & (f < hi_) for lo_, hi_ in ((0, 50), (50, 150), (150, BAND_HZ + 1e-9))]
        out[5 * j:5 * j + 5] = (abs(r[k]), lags[k] / fs,
                                *[coh[m_].mean() if m_.any() else np.nan for m_ in bands])
    good = np.isfinite(x).all(axis=1)
    if good.sum() >= MIN_SAMPLES:
        mx, my, mz = x[good].mean(axis=0)
        if np.hypot(mx, my) > 1e-9:
            az = np.arctan2(my, mx)
            out[15:] = (np.cos(az), np.sin(az), np.arctan2(mz, np.hypot(mx, my)))
    return out
