"""Lab features for all 10 Nonastreda tools (LOTO needs every tool).

The tool_lab cache (artifacts/tool_lab/cache/<code>/nonastreda) holds only the 8 outer-fold-0 source tools of the
old 5x2 split. This module builds the missing tools with the SAME reader and descriptors (tool_lab.common._windows,
wp02.features.physical_features, tool_lab.descriptors) and the SAME DINOv2 preprocessing (tool_lab.dino_wear),
into a separate folder, so the existing caches and their code hash stay untouched. Labels are never read here.

    python -B -m rca_analysis.hdp_lab.features          # builds missing tools, then verifies all 10 load
"""

import json
import os
import time
from dataclasses import fields
from pathlib import Path

import numpy as np

from rca_analysis.tool_lab import common, descriptors
from rca_analysis.tool_lab.dino_wear import load_dino
from wp01.acquire import sha
from wp02.data import CLOCK, Release, contexts
from wp02.features import physical_features

DS = "nonastreda"
EXTRA = common.CACHE / common._code_hash() / "hdp_lab_extra"
TOOLS = [f"T{i}" for i in range(1, 11)]


def _missing():
    have = set(json.loads((common.CACHE / common._code_hash() / DS / "manifest.json").read_text())["tools"])
    return [u for u in TOOLS if u not in have]


def build_force(tools, log=print):
    from scipy.io import loadmat
    release, raw = Release(), common.raw_root()
    EXTRA.mkdir(parents=True, exist_ok=True)
    native = {r["rid"]: r for r in release.read(f"{DS}/native-source-index.json")}
    meta = release.read(f"{DS}/physical-context.json")
    events = release.read(f"{DS}/{CLOCK[DS]}/inputs.json")
    rows = loadmat(raw / "raw/nonastreda/forces_xyz_raw.mat", variable_names=["baseDatastore"],
                   simplify_cells=True)["baseDatastore"]
    mat = {Path(str(r[0])).stem: r[3] for r in rows}
    for tool in tools:
        dest = EXTRA / f"{tool}.npz"
        if dest.exists():
            continue
        t0 = time.monotonic()
        acc = {f.name: [] for f in fields(common.ToolData) if f.name not in ("tool", "context")}
        for event, x, t, fs in common._windows(release, DS, raw, tool, events, native, mat):
            acc["ids"].append(event["event_id"])
            acc["operation"].append(event["operation"])
            acc["tau"].append(event["tau_s"])
            if x is None:
                for k, shp in (("absolute", (3, 8)), ("joint", (12,)), ("catch", (3, 24)), ("spectral", (3, 3)),
                               ("cross", (18,)), ("window", (3, common.WINDOW))):
                    acc[k].append(np.full(shp, np.nan))
                acc["force"].append(False)
                continue
            a, j = physical_features(x, t, fs)
            acc["absolute"].append(a)
            acc["joint"].append(j)
            acc["catch"].append(descriptors.catch24(x))
            acc["spectral"].append(descriptors.spectral(x, t, fs))
            acc["cross"].append(descriptors.cross_axis(x, t, fs))
            acc["window"].append(common.block_window(x, t))
            acc["force"].append(True)
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, context=contexts(meta[tool]), **{k: np.asarray(v) for k, v in acc.items()})
        os.replace(tmp, dest)
        log(f"force {tool}: {len(acc['ids'])} events, {time.monotonic() - t0:.0f} s")


def build_dino(data, log=print):
    """DINOv2 CLS + 8 pools per pass-end photo for `data` tools, cached in EXTRA (never the tool_lab file)."""
    import torch
    from PIL import Image
    from wp04.encoders import image_transform, spatial_pool
    dest = EXTRA / "dino9.npz"
    have = dict(np.load(dest)) if dest.exists() else {}
    todo = [u for u in data if u not in have]
    if not todo:
        return
    native = {r["rid"]: r for r in Release().read(f"{DS}/native-source-index.json")}
    folder = common.raw_root() / "raw/nonastreda"
    model = load_dino()
    torch.set_num_threads(4)
    for u in todo:
        d = data[u]
        feats = np.full((len(d.ids), 9, 384), np.nan, np.float32)
        batch = []
        for e in d.ids:
            rid = str(e).removesuffix("/end")
            p = folder / native[rid]["image"]
            if sha(p) != native[rid]["image_hash"]:
                raise AssertionError(f"photo hash mismatch {p}")
            with Image.open(p) as im:
                batch.append(image_transform(im, None)[0])
        with torch.inference_mode():
            for s in range(0, len(batch), 16):
                feats[s:s + 16] = spatial_pool(model(pixel_values=torch.stack(batch[s:s + 16])).last_hidden_state).numpy()
        have[u] = feats
        log(f"dino {u}: {len(batch)} photos")
    np.savez_compressed(dest, **have)


def build_extended(tools):
    """Extend the release-closed tools past 'dulled' with tool_lab.extended.build, writing under EXTRA (CACHE
    redirected for the call, so the shared nonastreda_ext cache and its manifest are never touched)."""
    from rca_analysis.tool_lab import extended
    base = {}
    for u in tools:
        with np.load(EXTRA / f"{u}.npz", allow_pickle=False) as f:
            base[u] = common.ToolData(tool=u, **{k: f[k] for k in f.files})
    saved = common.CACHE
    common.CACHE = EXTRA
    try:
        return extended.build(base)
    finally:
        common.CACHE = saved


def load_all():
    """({tool: extended ToolData}, {tool: (n, 9, 384) DINOv2}) for all 10 tools (full lives, past 'dulled')."""
    from rca_analysis.tool_lab import extended
    data = extended.build(common.load(DS))  # the 8 cached tools (cache hit)
    data.update(build_extended([u for u in TOOLS if u not in data]))
    with np.load(common.CACHE / common._code_hash() / "nonastreda_dino9.npz") as f:
        dino = {u: f[u] for u in f.files}
    with np.load(EXTRA / "dino9.npz") as f:
        dino.update({u: f[u] for u in f.files})
    for u in TOOLS:
        if len(dino[u]) != len(data[u].ids):
            raise ValueError(f"dino/force event count differs for {u}")
    return data, dino


if __name__ == "__main__":
    miss = _missing()
    build_force(miss)
    extra = {}
    for u in miss:
        with np.load(EXTRA / f"{u}.npz", allow_pickle=False) as f:
            extra[u] = common.ToolData(tool=u, **{k: f[k] for k in f.files})
    build_dino(build_extended(miss))
    data, dino = load_all()
    print({u: (len(data[u].ids), dino[u].shape) for u in TOOLS})
