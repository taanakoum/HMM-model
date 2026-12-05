"""Verify acquisition sources and index native records independently of their labels."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import tempfile
import zipfile
import zlib
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.ndimage import uniform_filter1d


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf8", dir=path.parent, delete=False
    ) as file:
        temp = Path(file.name)
        try:
            file.write(payload)
        except BaseException:
            file.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def wave_hash(values):
    # One canonical little-endian array, sample-major and fixed Fx,Fy,Fz order.
    if values.ndim != 2 or values.shape[1] != 3 or not len(values):
        raise ValueError("Expected a nonempty sample-by-three force recording")
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8")).hexdigest()


def verify(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"Acquisition checksum mismatch: {path}")
    return actual


def read_non(root, inventory):
    root = root / "raw/nonastreda"
    source = inventory["files"]
    for name in ("forces_xyz_raw.mat", "labels.csv", "labels_reg.csv"):
        verify(root / name, source[name]["sha256"])
    labels = rows(root / "labels.csv")
    reg = rows(root / "labels_reg.csv")
    by_id = {r["id"]: r for r in labels}
    if (
        len(by_id) != len(labels)
        or len(reg) != len(labels)
        or {r["id"] for r in reg} != set(by_id)
    ):
        raise ValueError("Nonastreda logical IDs disagree")
    data = loadmat(
        root / "forces_xyz_raw.mat",
        variable_names=["baseDatastore"],
        simplify_cells=True,
    )["baseDatastore"]
    records = {}
    for row in data:
        rid = Path(str(row[0])).stem
        match = re.fullmatch(r"(T[1-9]\d*)R([1-9]\d*)B([1-4])", rid)
        if not match or rid in records or rid not in by_id:
            raise ValueError(f"Ambiguous MAT record {rid}")
        label = by_id[rid]["image_label"].strip().lower()
        if label != str(row[1]).strip().lower() or label not in {
            "sharp",
            "used",
            "dulled",
        }:
            raise ValueError(f"Label conflict at {rid}")
        x = np.asarray(row[3]).T
        h = wave_hash(x)
        usable = bool(np.isfinite(x).all())
        lo, hi = 0, len(x)
        method = "raw_recorded_support"
        if usable and len(x) >= 20:
            env = np.sqrt(
                np.maximum(
                    0,
                    uniform_filter1d(
                        np.square(x, dtype=float).sum(axis=1), 20, mode="nearest"
                    ),
                )
            )
            baseline = float(np.median(env[:5000]))
            if baseline > np.finfo(float).eps:
                active = np.flatnonzero(env >= baseline / 2)
                lo, hi = int(active[0]), int(active[-1]) + 1
                method = "completed_pass_trim_20_5000_half"
        photo = f"tool/{rid}.jpg"
        ph = verify(root / photo, source[photo]["sha256"]) if photo in source else None
        records[rid] = dict(
            tool=match[1],
            run=int(match[2]),
            block=int(match[3]),
            rid=rid,
            image=photo if ph else None,
            image_hash=ph,
            label=label,
            hash=h,
            force_usable=usable,
            start_sample=lo,
            stop_sample=hi,
            samples=len(x),
            duration_s=(hi - lo) / 1000,
            timing_method=method,
        )
    if set(records) != set(by_id):
        raise ValueError("Missing MAT records")
    return list(records.values())


def sensor_info(payload):
    table = pd.read_csv(io.BytesIO(payload), header=None)
    if table.shape[1] != 6 or len(table) < 2:
        raise ValueError("Expected six columns and at least two timed samples")
    t = table.iloc[:, 5].to_numpy(dtype="datetime64[ns]")
    dt = np.diff(t.astype(np.int64))
    spacing = int(np.median(dt))
    if (
        np.isnat(t).any()
        or min(dt) <= 0
        or max(abs(dt - spacing)) > max(2000, 0.05 * spacing)
    ):
        raise ValueError("Invalid or discontinuous recording clock")
    x = table.iloc[:, 2:5].to_numpy(dtype=float)
    return dict(
        start_ns=int(t[0].astype(np.int64)),
        end_ns=int(t[-1].astype(np.int64)) + int(dt[0]),
        median_step_ns=spacing,
        min_step_ns=int(dt.min()),
        max_step_ns=int(dt.max()),
        samples=len(t),
        hash=wave_hash(x),
        force_usable=bool(np.isfinite(x).all()),
    )


def read_mat_set(raw, extracted, set_id, manifest, references):
    name = f"Set{set_id}.zip"
    archive_hash = verify(raw / name, manifest["files"][name]["sha256"])
    objects = {}
    with zipfile.ZipFile(raw / name) as archive:
        members = [
            i
            for i in archive.infolist()
            if not i.is_dir()
            and i.filename.split("/")[1:2] in (["images"], ["sensordata"])
        ]
        if (
            len(set(i.filename for i in members)) != len(members)
            or {i.filename for i in members} != references
        ):
            raise ValueError(f"{name} archive and metadata membership differ")
        for member in members:
            rel = PurePosixPath(member.filename)
            if (
                rel.parts[0] != f"Set{set_id}"
                or len(rel.parts) != 3
                or ".." in rel.parts
            ):
                raise ValueError(f"Invalid member {rel}")
            data = (extracted / rel).read_bytes()
            if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
                raise ValueError(f"{rel} differs from verified archive member")
            item = dict(
                file_sha256=hashlib.sha256(data).hexdigest(), archive_crc32=member.CRC
            )
            if rel.parts[1] == "sensordata":
                item.update(sensor_info(data))
            objects[member.filename] = item
    return dict(archive_sha256=archive_hash, objects=objects)


def acquire(project, destination):
    data = project / "data"
    pinned = json.loads(Path("REUSE_MANIFEST.json").read_bytes())
    manifests = {}
    for d in ("nonastreda", "matwi"):
        file = data / "raw" / d / "MANIFEST.json"
        expected = next(
            r["checksum"]
            for r in pinned["entries"]
            if r["purpose"] == "acquisition provenance"
            and Path(r["local_path"]).parent.name == d
        )
        verify(file, expected)
        manifests[d] = json.loads(file.read_bytes())
    write_json(destination / "nonastreda.json", read_non(data, manifests["nonastreda"]))
    raw, extracted = data / "raw/matwi", data / "extracted/matwi"
    for filename in ("labels.csv", "sets.csv", "README.md"):
        verify(extracted / filename, manifests["matwi"]["files"][filename]["sha256"])
    labels = rows(extracted / "labels.csv")
    for number in sorted({int(r["Set"]) for r in labels}):
        references = {
            r[k].removeprefix("MATWI/")
            for r in labels
            if int(r["Set"]) == number
            for k in ("ImageFile", "SensorFile")
            if r[k]
        }
        result = read_mat_set(raw, extracted, number, manifests["matwi"], references)
        write_json(destination / f"matwi-{number:02}.json", result)
        print(f"Verified Set{number}: {len(references)} acquisitions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("D:/Project14"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/wp01/acquisitions")
    )
    args = parser.parse_args()
    acquire(args.project, args.output)
