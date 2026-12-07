"""Redirect the reviewed (hash-locked) extractors and event builders to all-tool WP09 caches.

The locked modules hard-wire outer fold 0 source tools and their artifact folders. Rather than edit
them, WP09 rebinds their module-level paths and scope functions. Every rebinding is listed here and
checked by tests/unit/test_wp09_paths.py. Folder depth is preserved (ROOT/artifacts/<name>) because
wp07_repair.inputs derives ROOT from OUT.parents[1].

Label sets (configs/wp09.json "label_set", user decision 2026-12-07): when set, Release.read serves the
pinned label-set targets file for that dataset instead of the release's; nothing else is overlaid.
"""

import json

from wp02.data import CLOCK, ROOT, Release

LABELSETS = ROOT / "labelsets"
_RELEASE_READ = Release.read  # the reviewed, hash-locked reader (kept for everything not overlaid)


def label_overlay():
    """{"<ds>/<clock>/targets.json": (path, sha256)} from configs/wp09.json "label_set" ({} = release labels).

    A label set replaces ONLY the targets file of the listed dataset: the same landmark rows (event ids, order) as
    the release, with labels from another, registered endpoint definition. Inputs, folds, features and scoring
    code are untouched. The file is SHA-256 pinned in the config and frozen by wp09.freeze."""
    spec = json.loads((ROOT / "configs/wp09.json").read_bytes()).get("label_set") or {}
    out = {}
    for ds, s in spec.items():
        if ds.startswith("_"):
            continue
        out[f"{ds}/{CLOCK[ds]}/targets.json"] = (ROOT / s["file"], s["sha256"])
    return out


def _read_with_labels(self, name):
    entry = LABEL_OVERLAY.get(name)
    if entry is None:
        return _RELEASE_READ(self, name)
    from wp01.acquire import sha

    path, digest = entry
    if sha(path) != digest:
        raise ValueError(f"Label set {path} differs from its pinned SHA-256 in configs/wp09.json")
    content = json.loads(path.read_bytes())["content"]
    release = _RELEASE_READ(self, name)
    if [r["event_id"] for r in content["landmarks"]] != [r["event_id"] for r in release["landmarks"]] \
            or sorted(t["tool"] for t in content["tails"]) != sorted(t["tool"] for t in release["tails"]):
        raise ValueError(f"Label set {path} does not cover exactly the release's landmark rows and tools")
    return content


LABEL_OVERLAY = label_overlay()
if LABEL_OVERLAY:  # every wp09 entry point (train, score, recompute, fewshot, diagnose, ...) imports this module
    Release.read = _read_with_labels

DESCRIPTORS = ROOT / "artifacts/wp09-descriptors"  # replaces wp02.data.OUT
MULTIMODAL = ROOT / "artifacts/wp09-multimodal"  # replaces wp06.multimodal_features.OUT
MANTIS = ROOT / "artifacts/wp09-mantis"  # replaces wp07_repair.warning.OUT for features
FREEZE = ROOT / "configs/wp09-freeze.json"
ENCODERS = ROOT / "configs/encoders.json"


def raw_root():
    """Raw data root: $P14_DATA on Ruche, the laptop data folder otherwise."""
    import os
    from pathlib import Path

    return Path(os.environ.get("P14_DATA", "D:/Project14/data"))


def hub_snapshot(kind):
    """Pinned encoder snapshot inside the Hugging Face cache ($HF_HOME/hub), checksum-verified.

    Replaces wp04.encoders.snapshot (which reads laptop paths from REUSE_MANIFEST.json). Every file
    must match the audited SHA-256 recorded in configs/encoders.json; nothing is downloaded here.
    """
    import os
    from pathlib import Path

    from wp01.acquire import sha

    spec = json.loads(ENCODERS.read_bytes())["encoders"][kind]
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub")
    folder = hub / ("models--" + spec["repo"].replace("/", "--")) / "snapshots" / spec["revision"]
    for name, digest in spec["files"].items():
        f = folder / name
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: run python -B -m wp09.prefetch on the login node")
        if sha(f) != digest:
            raise ValueError(f"{f} differs from the audited checkpoint bytes")
    return folder


def run_datasets():
    """Datasets of the current run (configs/wp09.json run_datasets; both when absent)."""
    p = json.loads((ROOT / "configs/wp09.json").read_bytes())
    return [ds for ds in CLOCK if ds in p.get("run_datasets", list(CLOCK))]


def all_units(ds, release=None):
    folds = Release.read(release or Release(), f"{ds}/folds.json")  # never the all-tool override
    units = sorted(set(folds[0]["train"]) | set(folds[0]["test"]))
    for f in folds:
        if sorted(set(f["train"]) | set(f["test"])) != units or set(f["train"]) & set(f["test"]):
            raise ValueError(f"Outer folds of {ds} do not partition one tool set")
    tests = sorted(u for f in folds for u in f["test"])
    if tests != units:
        raise ValueError(f"Each {ds} tool must be tested exactly once")
    return units


class AllToolRelease(Release):
    """Release whose fold-0 'train' scope is every tool. Used only for label-free extraction."""

    def read(self, name):
        content = super().read(name)
        if name.endswith("/folds.json"):
            ds = name.split("/")[0]
            content = [dict(content[0], train=all_units(ds, self), test=[])] + content[1:]
        return content


def canonical_all(ds):
    rel = Release()
    units = all_units(ds, rel)
    events = rel.read(f"{ds}/{CLOCK[ds]}/inputs.json")
    return {u: [e for e in events if e["tool"] == u] for u in units}


def descriptor_cache():
    """Directory holding <ds>/<tool>.npz for every tool (wp02 Series format)."""
    hits = sorted((DESCRIPTORS / "cache").glob("*/nonastreda/manifest.json"))
    if len(hits) != 1:
        raise FileNotFoundError("Build WP09 features first: python -B -m wp09.extract")
    return hits[0].parent.parent


def use_all_tool_caches(extraction=False):
    """Point the locked event builders at the WP09 all-tool caches (call once per process).

    extraction=True also rebinds the Mantis extractor (imports transformers; not needed to train).
    """
    import wp06.multimodal_features as mf
    import wp06.real_development as rd
    import wp06.train_multimodal_history as tmh
    import wp07_repair.inputs as ri

    cache = descriptor_cache()
    mf.OUT = tmh.OUT = ri.MM = MULTIMODAL
    mf.canonical = tmh.canonical = canonical_all
    mf.CACHE = rd.CACHE = cache
    ri.OUT = MANTIS
    if extraction:
        import wp04.encoders as enc
        import wp04.run as wr
        import wp07_repair.features as rf

        # the reviewed extractors loop over their module-level CLOCK: restrict it to the run
        mf.CLOCK = rf.CLOCK = {ds: CLOCK[ds] for ds in run_datasets()}

        rf.MM, rf.canonical, rf.OUT = MULTIMODAL, canonical_all, MANTIS
        enc.snapshot = rf.snapshot = hub_snapshot  # load_encoder resolves through enc.snapshot
        wr.RAW = mf.RAW = rf.RAW = raw_root()
    return cache


def manifest(path):
    return json.loads(path.read_bytes())
