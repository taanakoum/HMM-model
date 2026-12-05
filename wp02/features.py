"""Native-rate measured descriptors. NaN denotes an unknown scalar before packing."""
import numpy as np
from scipy.signal import welch


def physical_features(x, time_s, fs, valid=None):
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(time_s, dtype=np.float64)
    if x.shape != (len(t), 3) or not np.isfinite(fs) or fs <= 0:
        raise ValueError("Expected aligned native time and three calibrated force axes")
    good = np.isfinite(x) & np.isfinite(t[:, None])
    if valid is not None:
        if np.shape(valid) != x.shape:
            raise ValueError("Invalid sample mask shape")
        good &= valid
    dt = np.diff(t)
    contiguous = (dt > 0) & (np.abs(dt - 1/fs) <= max(2e-6, .05/fs))
    axis = np.full((3, 8), np.nan)
    joint = np.full(12, np.nan)
    n = round(.256 * fs)
    for c in range(3):
        values = x[good[:, c], c]
        if len(values) >= 32:
            mean = values.mean()
            sd = values.std()
            rms = np.sqrt(np.mean(values**2))
            axis[c, :4] = (np.arcsinh(mean), np.log(rms+1e-6), np.log(sd+1e-6),
                           np.log(np.quantile(abs(values), .95, method="linear")+1e-6))
            if rms > 1e-6:
                axis[c, 4] = np.log(abs(values).max()/rms+1e-8)
            if sd > 1e-6:
                normalized = (values-mean)/sd
                axis[c, 5:7] = np.arcsinh([np.mean(normalized**3), np.mean(normalized**4)-3])
                adjacent = good[:-1,c] & good[1:,c] & contiguous
                if adjacent.sum() >= 31:
                    derivative = np.diff(x[:,c])[adjacent]/dt[adjacent]
                    axis[c,7] = np.log(np.sqrt(np.mean(derivative**2))/sd+1e-8)
        if n < 2 or len(values) < n:
            continue
        connected = contiguous & good[:-1,c] & good[1:,c]
        starts = np.flatnonzero(good[:,c] & ~np.r_[False, connected])
        stops = np.flatnonzero(good[:,c] & ~np.r_[connected, False])+1
        powers = []
        weights = []
        for start, stop in zip(starts, stops, strict=True):
            if stop-start < n:
                continue
            freq, p = welch(x[start:stop,c], fs=fs, window="hann", nperseg=n, noverlap=n//2,
                            nfft=n, detrend="constant", scaling="density")
            powers.append(p)
            weights.append(1+(stop-start-n)//(n-n//2))
        if powers:
            psd = np.average(powers, axis=0, weights=weights)
            band = freq <= 500
            if band.sum() >= 2 and psd[band].sum() > 0:
                mass = psd[band]/psd[band].sum()
                nonzero = mass[mass>0]
                joint[6+c] = -(nonzero*np.log(nonzero)).sum()/np.log(band.sum())
                joint[9+c] = mass[freq[band]>=150].sum()
    for j,(a,b) in enumerate(((0,1),(0,2),(1,2))):
        ok = good[:,a] & good[:,b]
        if ok.sum() >= 32:
            va, vb = x[ok,a], x[ok,b]
            if min(va.std(),vb.std()) > 1e-6:
                joint[j] = np.corrcoef(va,vb)[0,1]
                joint[3+j] = .5*np.log(np.mean(va**2)/np.mean(vb**2))
    return axis,joint


def fallback_reference(series):
    """Weighted componentwise median; each eligible training tool has equal total mass."""
    out=np.full((3,8),np.nan)
    for c,j in np.ndindex(out.shape):
        values,weights=[],[]
        for tool in series:
            a=tool.absolute[tool.operation<=4,c,j]
            a=a[np.isfinite(a)]
            if len(a):
                values.extend(a)
                weights.extend([1/len(a)]*len(a))
        if values:
            order=np.argsort(values)
            cumulative=np.cumsum(np.array(weights)[order])
            ordered=np.array(values)[order]
            half=cumulative[-1]/2
            k=np.searchsorted(cumulative,half-1e-12)
            out[c,j]=(ordered[k]+ordered[k+1])/2 if k+1<len(ordered) and np.isclose(cumulative[k],half,rtol=0,atol=1e-12) else ordered[k]
    return out


def replay(ops, absolute, joint, fallback):
    if any(np.diff(ops)<=0) or len(ops)!=len(absolute) or len(ops)!=len(joint):
        raise ValueError("Expected increasing logical operations")
    values=np.full((len(ops),60),np.nan)
    modes=np.zeros((len(ops),3,3))
    history=[[] for _ in range(3)]
    for i,op in enumerate(ops):
        for c in range(3):
            current=absolute[i,c]
            if not np.isfinite(current).any():
                continue
            base=fallback[c].copy()
            for j in range(8):
                pool=[a[j] for a in history[c] if np.isfinite(a[j])]
                if pool:
                    base[j]=np.median(pool)
            mode=(2 if op>4 else 1) if history[c] else 0
            modes[i,c,mode]=1
            values[i,16*c:16*c+16]=np.r_[current,current-base]
            if op<=4:
                history[c].append(current.copy())
        values[i,48:]=joint[i]
    return values,modes.reshape(-1,9)
