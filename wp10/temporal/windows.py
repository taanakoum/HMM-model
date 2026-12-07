"""Raw causal force windows for trained temporal encoders (VLT-HMM M2).

The window of a pass is exactly the one the WP09 descriptors use (wp02/data.py:124-128): the last 8192 samples of the
trimmed active pass, Fx/Fy/Fz in fixed order, 1000 Hz assumed (docs/vlt-hmm/AUDIT.md §3). Windows are keyed by the
force reading key (the wave sha256 of the release), so packing can look them up from replay readings. Shorter passes
are front-padded; `length` gives the number of real samples. Label-free; nothing is fitted here.
"""
from pathlib import Path

import numpy as np

LENGTH = 8192
_STORE = {}


def window(x, start, stop, length=LENGTH):
    """(3, length) float32 window (front-padded with zeros) and the number of real samples."""
    x = np.asarray(x, np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("expected samples x 3 force array")
    seg = x[max(start, stop - length):stop]
    out = np.zeros((3, length), np.float32)
    if len(seg):
        out[:, length - len(seg):] = seg.T
    return out, len(seg)


def store(ds="nonastreda"):
    """{wave hash: (window, length)} for every usable force record of the dataset; loaded once per process."""
    if ds in _STORE:
        return _STORE[ds]
    if ds != "nonastreda":
        raise NotImplementedError("raw force windows are implemented for Nonastreda only")
    from scipy.io import loadmat

    from wp02.data import Release
    from wp09 import paths
    native = Release().read(f"{ds}/native-source-index.json")
    raw = Path(paths.raw_root()) / "raw/nonastreda/forces_xyz_raw.mat"
    rows = loadmat(raw, variable_names=["baseDatastore"], simplify_cells=True)["baseDatastore"]
    mat = {Path(str(r[0])).stem: r[3] for r in rows}
    out = {}
    for r in native:
        if r.get("force_usable") and r["rid"] in mat:
            out[r["hash"]] = window(np.asarray(mat[r["rid"]]).T, r["start_sample"], r["stop_sample"])
    _STORE[ds] = out
    return out
