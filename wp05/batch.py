"""Pack visible acquisitions only. Rebuild tool-local force references in each view."""

import numpy as np
import torch
from wp02.features import replay as physical_replay

SHAPES = {"F": (3, 4, 256), "I": (9, 384), "T": (1, 1024)}


def pack(views, fallback):
    b = len(views)
    n = max(map(len, views))
    shape = (b, n)
    x = {k: np.zeros((*shape, *s), np.float32) for k, s in SHAPES.items()}
    masks = {k: np.zeros((*shape, *s[:-1]), bool) for k, s in SHAPES.items()}
    valid = np.zeros(shape, bool)
    query = valid.copy()
    interact = valid.copy()
    times = np.zeros(shape)
    object_count = np.zeros(shape, dtype=np.int64)
    cap = np.zeros((*shape, 3))
    quality = np.full((*shape, 3, 5), np.nan, np.float32)
    physical = np.full((*shape, 60), np.nan, np.float32)
    refs = np.zeros((*shape, 3, 3), np.float32)
    axes = np.zeros((*shape, 3), bool)
    for i, view in enumerate(views):
        operations = []
        indices = []
        absolute = []
        joint = []
        for j, p in enumerate(view):
            valid[i, j] = True
            query[i, j] = p.query
            times[i, j] = p.time
            object_count[i, j] = len(
                {key for keys in p.ancestry.values() for key in keys}
            )
            interact[i, j] = p.interaction
            for k, r in p.readings.items():
                data = r.payload
                m = "FIT".index(k)
                x[k][i, j] = data["x"]
                masks[k][i, j] = data["mask"]
                quality[i, j, m] = data["quality"]
                cap[i, j, m] = r.capture
                if k == "F":
                    axes[i, j] = data["axes"]
                    a = np.where(axes[i, j, :, None], data["absolute"], np.nan)
                    operations.append(p.op)
                    indices.append(j)
                    absolute.append(a)
                    joint.append(data["joint"])
        if indices:
            vals, modes = physical_replay(
                np.array(operations), np.array(absolute), np.array(joint), fallback
            )
            physical[i, indices] = vals
            refs[i, indices] = modes.reshape(-1, 3, 3)
    fields = dict(
        object_count=object_count,
        valid=valid,
        query=query,
        interaction=interact,
        times=times,
        capture=cap,
        quality=quality,
        physical=physical,
        reference=refs,
        axes=axes,
    )
    return {
        **{k: torch.from_numpy(v) for k, v in fields.items()},
        "x": {k: torch.from_numpy(v) for k, v in x.items()},
        "mask": {k: torch.from_numpy(v) for k, v in masks.items()},
    }
