"""Prepare content-addressed lifecycle inputs, isolated supervision and group folds."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from .acquire import acquire, rows, sha, verify, write_json
from .lifecycle import matwi, nonastreda, stamp_ns
from .spectra import audit_bands
from .splits import splits


SCOPES = dict(fit_scope=[], support_scope=[], query_scope=[])


def hash_json(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def seal(index):
    files = {
        f.name: sha(f) for f in sorted(index.glob("*.json")) if f.name != "index.json"
    }
    if set(files) != {"nonastreda.json", *(f"matwi-{i:02}.json" for i in range(1, 18))}:
        raise ValueError("Incomplete acquisition index")
    info = dict(
        **SCOPES,
        version="native-index-v1",
        parser_sha256=sha(Path(__file__).with_name("acquire.py")),
        reuse_manifest_sha256=sha(Path("REUSE_MANIFEST.json")),
        files=files,
    )
    write_json(index / "index.json", info)
    return sha(index / "index.json")


def prepare_events(raw_manifest, label_config):
    """Return immutable event/target records and tail supervision with distinct data routes."""
    dataset = label_config["dataset"]
    clock = label_config["clock_version"]
    if (
        dataset == "nonastreda"
        and label_config["endpoint_rule"] == "first_recorded_image_label_dulled_v1"
    ):
        return nonastreda(raw_manifest["records"], clock)
    if (
        dataset == "matwi"
        and clock == "matwi-inclusive-ns-v1"
        and label_config["endpoint_rule"] == "end_of_recorded_cutting_v1"
    ):
        return matwi(raw_manifest["rows"], raw_manifest["objects"])
    raise ValueError("Unregistered dataset, clock or endpoint rule")


def physical_context(settings):
    """Map only unambiguous set-level operating settings. Keep raw metadata in the audit."""
    mapped = {}
    for row in settings:
        tool = f"Set{int(row[''].split()[-1]):02}"
        values = {}
        for field, column in (
            ("cutting_speed_m_min", "Vc"),
            ("feed_per_tooth_mm", "fz"),
            ("axial_depth_mm", "Ap"),
        ):
            values[field] = None if row[column] in {"", "?"} else float(row[column])
        mapped[tool] = dict(
            **values,
            material=row["material"].strip(),
            known={k: v is not None for k, v in values.items()},
            physical_group=tool,
            insert_count=int(row["z"]),
            source="sets.csv",
        )
    return mapped


def build(project, output, index_path, expected_index_sha):
    started = time.perf_counter()
    cpu = time.process_time()
    data = project / "data"
    verify(index_path, expected_index_sha)
    index = json.loads(index_path.read_bytes())
    if index["parser_sha256"] != sha(Path(__file__).with_name("acquire.py")) or index[
        "reuse_manifest_sha256"
    ] != sha(Path("REUSE_MANIFEST.json")):
        raise ValueError("Stale parser or source inventory")
    directory = index_path.parent
    for name, h in index["files"].items():
        verify(directory / name, h)
    non = json.loads((directory / "nonastreda.json").read_bytes())
    objects = {}
    for f in sorted(directory.glob("matwi-*.json")):
        group = json.loads(f.read_bytes())["objects"]
        if set(group) & set(objects):
            raise ValueError("Ambiguous MATWI path")
        objects.update(group)
    raw = data / "extracted/matwi"
    origin = data / "raw/matwi/MANIFEST.json"
    inventory = json.loads(Path("REUSE_MANIFEST.json").read_bytes())
    verify(
        origin,
        next(
            r["checksum"]
            for r in inventory["entries"]
            if r["purpose"] == "acquisition provenance"
            and Path(r["local_path"]).parent.name == "matwi"
        ),
    )
    metadata = json.loads(origin.read_bytes())["files"]
    for name in ("labels.csv", "sets.csv", "README.md"):
        verify(raw / name, metadata[name]["sha256"])
    mat_rows = rows(raw / "labels.csv")
    settings = rows(raw / "sets.csv")
    output.mkdir(parents=True, exist_ok=True)
    code = {f.name: sha(f) for f in sorted(Path(__file__).parent.glob("*.py"))}
    preprocessing = hash_json(code)
    with tempfile.TemporaryDirectory(prefix="build-", dir=output) as temp:
        stage = Path(temp)

        def emit(name, content, **metadata):
            write_json(
                stage / name,
                dict(
                    **SCOPES,
                    preprocessing_hash=preprocessing,
                    acquisition_index_sha256=expected_index_sha,
                    **metadata,
                    content=content,
                ),
            )

        for dataset, clock, rule in (
            ("nonastreda", "non-gap-v1", "first_recorded_image_label_dulled_v1"),
            ("nonastreda", "non-recorded-v1", "first_recorded_image_label_dulled_v1"),
            ("matwi", "matwi-inclusive-ns-v1", "end_of_recorded_cutting_v1"),
        ):
            manifest = (
                dict(records=non)
                if dataset == "nonastreda"
                else dict(rows=mat_rows, objects=objects)
            )
            cfg = dict(dataset=dataset, clock_version=clock, endpoint_rule=rule)
            # Only this function handling supervision sees annotations and closure factors.
            result, audit, duplicates = prepare_events(manifest, cfg)
            prefix = f"{dataset}/{clock}"
            emit(
                f"{prefix}/inputs.json",
                [asdict(e) for inp, _, _ in result for e in inp],
                routing=dict(
                    **cfg,
                    target_kind=result[0][2]["target_kind"],
                    time_unit="cutting_seconds",
                ),
            )
            emit(
                f"{prefix}/targets.json",
                dict(
                    landmarks=[asdict(t) for _, targets, _ in result for t in targets],
                    tails=[tail for _, _, tail in result],
                ),
            )
            emit(f"{prefix}/source-audit.json", audit)
            if dataset == "matwi":
                observed_images = {
                    e.source_id
                    for events, _, _ in result
                    for e in events
                    if e.kind == "inspection"
                }
                acquisitions = {}
                for annotation in audit:
                    key = annotation["ImageFile"].removeprefix("MATWI/")
                    if key:
                        acquisitions.setdefault(key, []).append(annotation["csv_line"])
                ends = {
                    tail["tool"]: events[-1].availability_ns
                    for events, _, tail in result
                }
                emit(
                    "matwi/image-disposition.json",
                    [
                        dict(
                            path=key,
                            source_lines=lines,
                            used_once=key in observed_images,
                            final_or_later_capture=stamp_ns(
                                mat_rows[lines[0] - 2]["ImageDateTime"]
                            )
                            >= ends[f"Set{int(mat_rows[lines[0] - 2]['Set']):02}"],
                        )
                        for key, lines in sorted(acquisitions.items())
                    ],
                )
            if clock == "non-recorded-v1":
                continue
            emit(f"{dataset}/duplicate-decisions.json", duplicates)
            groups = [tail["tool"] for _, _, tail in result]
            folds = splits(dataset, groups)
            emit(f"{dataset}/folds.json", folds)
            native = {r["rid"]: r for r in non} if dataset == "nonastreda" else objects
            emit(
                f"{dataset}/source-band-audit.json",
                audit_bands(dataset, folds, result, data, native),
            )
        emit("matwi/set-metadata.json", settings)
        emit("matwi/physical-context.json", physical_context(settings))
        emit(
            "nonastreda/physical-context.json",
            {
                r["tool"]: dict(
                    physical_group=r["tool"],
                    cutting_speed_m_min=None,
                    feed_per_tooth_mm=None,
                    axial_depth_mm=None,
                    material=None,
                    known=dict(
                        cutting_speed_m_min=False,
                        feed_per_tooth_mm=False,
                        axial_depth_mm=False,
                    ),
                )
                for r in non
            },
        )
        emit(
            "nonastreda/native-source-index.json",
            [{k: v for k, v in r.items() if k != "label"} for r in non],
        )
        emit("matwi/native-source-index.json", objects)
        emit(
            "acquisition-provenance.json",
            dict(
                index=index,
                archives={
                    f.stem: json.loads(f.read_bytes())["archive_sha256"]
                    for f in sorted(directory.glob("matwi-*.json"))
                },
            ),
        )
        files = {
            f.relative_to(stage).as_posix(): sha(f)
            for f in sorted(stage.rglob("*.json"))
        }
        release = dict(
            **SCOPES,
            acquisition_index_sha256=expected_index_sha,
            code_sha256=code,
            contract_sha256=sha(Path("Project14_Implementation_Prompt.md")),
            files=files,
        )
        identity = hash_json(release)
        location = output / "releases" / identity
        write_json(stage / "release.json", release)
        location.parent.mkdir(exist_ok=True)
        if not location.exists():
            try:
                os.replace(stage, location)
            except OSError:
                if not location.exists():
                    raise
        if stage.exists():
            verify(location / "release.json", sha(stage / "release.json"))
            for name, h in files.items():
                verify(location / name, h)
        write_json(
            output / "CURRENT.json",
            dict(
                **SCOPES,
                release=identity,
                manifest_sha256=sha(location / "release.json"),
            ),
        )
    return dict(
        release=identity,
        elapsed_s=time.perf_counter() - started,
        cpu_s=time.process_time() - cpu,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("D:/Project14"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/wp01"))
    parser.add_argument(
        "--index-sha256",
        help="Reuse the verified, content-addressed acquisition index.",
    )
    args = parser.parse_args()
    directory = args.output / "acquisitions"
    start = time.perf_counter()
    cpu = time.process_time()
    digest = args.index_sha256
    if not digest:
        acquire(args.project, directory)
        digest = seal(directory)
    result = build(args.project, args.output, directory / "index.json", digest)
    print(
        json.dumps(
            dict(
                **result,
                index_sha256=digest,
                total_wall_s=time.perf_counter() - start,
                total_cpu_s=time.process_time() - cpu,
                gpu_s=0,
            ),
            indent=2,
        )
    )
