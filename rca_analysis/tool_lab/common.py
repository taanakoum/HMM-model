"""Release access, labels, folds and one cached pass over the raw force windows.

The window reading mirrors wp02.data.cache_dataset exactly (same events, same trailing 8.192 s window,
same hash checks); the 60-value bank is computed with wp02.features.physical_features itself. On top,
each force event stores the lab descriptors (descriptors.py) and a 3 x 1024 block-averaged window for
MiniRocket. Nothing here reads a label; labels are loaded separately by `labels()`.
"""

import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wp01.acquire import sha, verify, wave_hash  # noqa: E402
from wp02.data import CLOCK, Release, contexts  # noqa: E402
from wp02.features import physical_features  # noqa: E402

from . import descriptors  # noqa: E402

LAB = Path(__file__).resolve().parent
CACHE = ROOT / "artifacts" / "tool_lab" / "cache"
WINDOW = 1024  # MiniRocket input length per axis (8.192 s -> 8 ms bins)


def raw_root():
    return Path(os.environ.get("P14_DATA", "D:/Project14/data"))


@dataclass(frozen=True)
class ToolData:
    tool: str
    ids: np.ndarray  # (n,) event ids, every pass-end event of the tool in order
    operation: np.ndarray  # (n,) logical operation (increasing)
    tau: np.ndarray  # (n,) exposure clock, seconds
    context: np.ndarray  # (6,) wp02 contexts(): 3 physical settings + 3 material flags
    absolute: np.ndarray  # (n, 3, 8) wp02 bank, per axis
    joint: np.ndarray  # (n, 12) wp02 bank, cross-axis
    catch: np.ndarray  # (n, 3, 24) catch24 per axis
    spectral: np.ndarray  # (n, 3, 3) spectral centroid / roll-off / median frequency per axis
    cross: np.ndarray  # (n, 18) extra cross-axis descriptors
    window: np.ndarray  # (n, 3, WINDOW) block-averaged window, NaN where unknown
    force: np.ndarray  # (n,) bool, a force window exists


def _code_hash():
    h = hashlib.sha256()
    for p in (LAB / "common.py", LAB / "descriptors.py", ROOT / "wp02/features.py"):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def block_window(x, t, length=WINDOW, span=8.192):
    """Average the trailing window into `length` equal time bins per axis (NaN bins stay NaN)."""
    out = np.full((3, length), np.nan)
    if len(t) == 0:
        return out
    edges = t[-1] - span + span * np.arange(length + 1) / length
    b = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, length - 1)
    for c in range(3):
        good = np.isfinite(x[:, c])
        s = np.bincount(b[good], x[good, c], minlength=length)
        n = np.bincount(b[good], minlength=length)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[c] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return out


def _windows(release, ds, raw, tool, events, native, mat):
    """Yield (event, x, t, fs) per pass-end event of `tool`, exactly as wp02.data.cache_dataset reads it."""
    import pandas as pd

    for event in events:
        if event["tool"] != tool or event["kind"] == "inspection":
            continue
        key = event["source_id"]
        if not key:
            yield event, None, None, None
            continue
        info = native[key]
        if ds == "nonastreda":
            x = mat[key].T
            if wave_hash(x) != event["source_hash"]:
                raise ValueError("Force identity drift")
            fs = 1000.0
            end = info["stop_sample"]
            x = x[max(info["start_sample"], end - 8192):end]
            t = np.arange(len(x)) / fs
        else:
            path = raw / "extracted/matwi" / key
            verify(path, info["file_sha256"])
            if info["hash"] != event["source_hash"]:
                raise ValueError("Force event identity differs")
            frame = pd.read_csv(path, header=None, usecols=[2, 3, 4, 5])
            stamps = frame[5].to_numpy(dtype="datetime64[ns]").astype("int64")
            fs = info["samples"] * 1e9 / (info["end_ns"] - info["start_ns"])
            lo = stamps.searchsorted(info["end_ns"] - 8192000000)
            x = frame.iloc[lo:, :3].to_numpy(dtype=float)
            t = (stamps[lo:] - stamps[lo]) * 1e-9
        yield event, x, t, fs


def build_cache(datasets=("nonastreda", "matwi"), log=print):
    """Read every outer-fold-0 source tool once; returns {ds: directory}. Idempotent (code-hash keyed)."""
    from scipy.io import loadmat

    release, raw, out = Release(), raw_root(), {}
    key = _code_hash()
    for ds in datasets:
        folds = release.read(f"{ds}/folds.json")[0]
        directory = CACHE / key / ds
        directory.mkdir(parents=True, exist_ok=True)
        native = release.read(f"{ds}/native-source-index.json")
        meta = release.read(f"{ds}/physical-context.json")
        events = release.read(f"{ds}/{CLOCK[ds]}/inputs.json")
        mat = {}
        if ds == "nonastreda":
            native = {r["rid"]: r for r in native}
            rows = loadmat(raw / "raw/nonastreda/forces_xyz_raw.mat", variable_names=["baseDatastore"],
                           simplify_cells=True)["baseDatastore"]
            mat = {Path(str(r[0])).stem: r[3] for r in rows}
        for tool in folds["train"]:
            dest = directory / f"{tool}.npz"
            if dest.exists():
                continue
            begin = time.monotonic()
            acc = {f.name: [] for f in fields(ToolData) if f.name not in ("tool", "context")}
            for event, x, t, fs in _windows(release, ds, raw, tool, events, native, mat):
                acc["ids"].append(event["event_id"])
                acc["operation"].append(event["operation"])
                acc["tau"].append(event["tau_s"])
                if x is None:
                    acc["absolute"].append(np.full((3, 8), np.nan))
                    acc["joint"].append(np.full(12, np.nan))
                    acc["catch"].append(np.full((3, 24), np.nan))
                    acc["spectral"].append(np.full((3, 3), np.nan))
                    acc["cross"].append(np.full(18, np.nan))
                    acc["window"].append(np.full((3, WINDOW), np.nan))
                    acc["force"].append(False)
                    continue
                a, j = physical_features(x, t, fs)
                acc["absolute"].append(a)
                acc["joint"].append(j)
                acc["catch"].append(descriptors.catch24(x))
                acc["spectral"].append(descriptors.spectral(x, t, fs))
                acc["cross"].append(descriptors.cross_axis(x, t, fs))
                acc["window"].append(block_window(x, t))
                acc["force"].append(True)
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, context=contexts(meta[tool]),
                                    **{k: np.asarray(v) for k, v in acc.items()})
            os.replace(tmp, dest)
            log(f"cache {ds} {tool}: {len(acc['ids'])} events, {time.monotonic() - begin:.0f} s")
        (directory / "manifest.json").write_text(json.dumps(dict(
            code=key, release=release.root.name, tools=folds["train"],
            sha256={u: sha(directory / f"{u}.npz") for u in folds["train"]}), indent=1))
        out[ds] = directory
    return out


def load(ds, directory=None):
    """{tool: ToolData} for the outer-fold-0 source tools of `ds`."""
    directory = directory or (CACHE / _code_hash() / ds)
    m = json.loads((directory / "manifest.json").read_text())
    out = {}
    for u in m["tools"]:
        verify(directory / f"{u}.npz", m["sha256"][u])
        with np.load(directory / f"{u}.npz", allow_pickle=False) as f:
            out[u] = ToolData(tool=u, **{k: f[k] for k in f.files})
    return out


def folds(ds):
    return Release().read(f"{ds}/folds.json")[0]


def labels(ds, data):
    """{tool: {event_id: rul_s}} of valid landmarks, exactly as wp02.run.run_dataset builds them."""
    by_id = {e: u for u, d in data.items() for e in d.ids}
    out = {u: {} for u in data}
    for row in Release().read(f"{ds}/{CLOCK[ds]}/targets.json")["landmarks"]:
        e = row["event_id"]
        if e in by_id and row["rul_valid"]:
            out[by_id[e]][e] = row["rul_s"]
    return out
