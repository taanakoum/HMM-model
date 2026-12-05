"""Assess a predeclared physical band using only each split's source recordings."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import welch

from .acquire import verify, wave_hash


def spectrum(x, fs):
    n = round(0.256 * fs)
    if fs / 2 < 500 or len(x) < n or not np.isfinite(x).all():
        raise ValueError("Insufficient native support for registered band probe")
    f, p = welch(
        x,
        fs=fs,
        axis=0,
        window="hann",
        nperseg=n,
        noverlap=n // 2,
        nfft=n,
        detrend="constant",
        scaling="density",
    )
    total = p.sum(axis=0)
    if min(total) <= 0:
        raise ValueError("Uninformative source spectrum")
    common = f <= 500
    return dict(
        fs_hz=fs,
        retained_native_power_fraction=(p[common].sum(axis=0) / total).tolist(),
        high_in_band_fraction=(
            p[(f >= 150) & common].sum(axis=0) / p[common].sum(axis=0)
        ).tolist(),
    )


def audit_bands(dataset, folds, results, data, native):
    selected = {}
    for events, _, tail in results:
        selected[tail["tool"]] = next(
            (e.source_id for e in events if e.kind == "pass_end" and e.source_id), None
        )
    if dataset == "nonastreda":
        mat = loadmat(
            data / "raw/nonastreda/forces_xyz_raw.mat",
            variable_names=["baseDatastore"],
            simplify_cells=True,
        )["baseDatastore"]
        non_arrays = {Path(str(row[0])).stem: row[3] for row in mat}
    spectra = {}
    suites = []
    for fold in folds:
        scopes = [("outer_train", fold["train"])] + [
            (f"inner_{i}", v["train"]) for i, v in enumerate(fold["inner"])
        ]
        for name, scope in scopes:
            measurements = []
            for tool in scope:
                source = selected[tool]
                if source is None:
                    measurements.append(
                        dict(tool=tool, source=None, status="no_eligible_force")
                    )
                    continue
                if source not in spectra:
                    info = native[source]
                    if dataset == "nonastreda":
                        a = non_arrays[source].T
                        if wave_hash(a) != info["hash"]:
                            raise ValueError("Nonastreda force identity drift")
                        fs = 1000.0
                        end = info["stop_sample"]
                        x = a[max(info["start_sample"], end - 8192) : end]
                    else:
                        path = data / "extracted/matwi" / source
                        verify(path, info["file_sha256"])
                        fs = info["samples"] * 1e9 / (info["end_ns"] - info["start_ns"])
                        x = pd.read_csv(
                            path, header=None, usecols=[2, 3, 4]
                        ).to_numpy()[-round(8.192 * fs) :]
                    spectra[source] = spectrum(x, fs)
                measurements.append(dict(tool=tool, source=source, **spectra[source]))
            suites.append(
                dict(
                    outer_fold=fold["fold"],
                    rotation=name,
                    fit_scope=scope,
                    support_scope=[],
                    query_scope=[],
                    band_hz=[0, 500],
                    high_split_hz=150,
                    measurements=measurements,
                )
            )
    return suites
