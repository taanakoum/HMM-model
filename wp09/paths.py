"""Redirect the reviewed (hash-locked) extractors and event builders to all-tool WP09 caches.

The locked modules hard-wire outer fold 0 source tools and their artifact folders. Rather than edit
them, WP09 rebinds their module-level paths and scope functions. Every rebinding is listed here and
checked by tests/unit/test_wp09_paths.py. Folder depth is preserved (ROOT/artifacts/<name>) because
wp07_repair.inputs derives ROOT from OUT.parents[1].
"""

import json

from wp02.data import CLOCK, ROOT, Release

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
