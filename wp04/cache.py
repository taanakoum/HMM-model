"""Atomic content-addressed records for immutable, unfitted encoder outputs."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
import numpy as np


def key(metadata):
    fields = {
        "dataset",
        "tool",
        "event_id",
        "clock",
        "label_version",
        "source_hash",
        "capture",
        "availability",
        "encoder_revision",
        "preprocessing",
        "modality",
        "requested_mask",
        "dependencies",
        "policy",
        "split",
        "fit_scope",
        "support_scope",
        "query_scope",
        "dtype",
        "implementation",
        "runtime",
    }
    if not fields <= metadata.keys() or metadata["dtype"] != "float32":
        raise ValueError("Incomplete cache identity")
    return hashlib.sha256(
        json.dumps(
            metadata, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def check_arrays(metadata, values, mask):
    shape = {"force": (3, 4, 256), "image": (9, 384), "text": (1, 1024)}[
        metadata["modality"]
    ]
    if (
        values.shape != shape
        or mask.shape != shape[:-1]
        or values.dtype != np.float32
        or mask.dtype != np.bool_
    ):
        raise ValueError("Invalid cached width, dtype or mask")
    if not np.isfinite(values).all() or (values[~mask] != 0).any():
        raise ValueError("Invalid or nonneutral cached payload")


def store(directory, metadata, values, mask):
    check_arrays(metadata, values, mask)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (key(metadata) + ".npz")
    if path.exists():
        old, oldmask = load(directory, metadata)
        if not np.array_equal(old, values) or not np.array_equal(oldmask, mask):
            raise ValueError("Conflicting output for immutable cache key")
        return path
    header = json.dumps([metadata, digest(values), digest(mask)], sort_keys=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
        temp = Path(f.name)
    try:
        with temp.open("wb") as f:
            np.savez(f, header=header, values=values, mask=mask)
        # Link publishes fully written content without clobbering another producer.
        try:
            os.link(temp, path)
        except FileExistsError:
            old, oldmask = load(directory, metadata)
            if not np.array_equal(old, values) or not np.array_equal(oldmask, mask):
                raise ValueError("Concurrent encoders produced different tensors")
    finally:
        temp.unlink(missing_ok=True)
    return path


def load(directory, metadata):
    with np.load(Path(directory) / (key(metadata) + ".npz"), allow_pickle=False) as f:
        m, a, b = json.loads(str(f["header"]))
        values, mask = f["values"], f["mask"]
    if m != metadata or digest(values) != a or digest(mask) != b:
        raise ValueError("Cache identity or payload checksum differs")
    check_arrays(metadata, values, mask)
    return values, mask
