"""Label-free all-tool feature extraction for WP09 (run once, locally or on a CPU node).

Reuses the reviewed extractors unchanged: wp02 descriptors, wp06 DINO/Qwen, wp07-repair Mantis and
measured quality. No target file is read. Outputs: artifacts/wp09-{descriptors,multimodal,mantis}.
"""

import json
import time
from pathlib import Path

import torch

from wp01.acquire import sha, write_json
from wp02.data import Release

from . import paths

RAW = paths.raw_root()  # $P14_DATA on Ruche


STAGES = ("descriptors", "multimodal", "maintenance", "mantis")  # maintenance: IT-006 log text (before mantis,
# whose text-quality features read the reports)


def maintenance_enabled():
    return bool(json.loads((paths.ROOT / "configs/wp09.json").read_bytes()).get("maintenance_log", {}).get("enabled"))


def stage(name, raw=RAW):
    """Run one extraction stage in this process; encoders are released when the process exits."""
    import wp02.data as wd

    torch.set_num_threads(2)
    t = time.monotonic()
    if name == "descriptors":
        wd.OUT = paths.DESCRIPTORS
        rel = paths.AllToolRelease()
        for ds in paths.run_datasets():
            directory, _ = wd.cache_dataset(rel, ds, raw, time.monotonic() + 7200)  # returns early if cached
            print("descriptors", ds, directory, flush=True)
    elif name == "multimodal":
        paths.use_all_tool_caches(extraction=True)
        import wp06.multimodal_features as mf

        mf.CFG = {**mf.CFG, "extract_cap_s": 7200}  # execution cap only; protocol hash unchanged
        mf.main()
    elif name == "maintenance":
        paths.use_all_tool_caches(extraction=True)
        from . import maintenance_log

        maintenance_log.rewrite_reports()
    else:
        paths.use_all_tool_caches(extraction=True)
        import wp07_repair.features as rf

        rf.main()
    return time.monotonic() - t


def done(name):
    if name == "descriptors":
        try:
            c = paths.descriptor_cache()
        except FileNotFoundError:
            return False
        return all((c / ds / "manifest.json").exists() for ds in paths.run_datasets())
    if name == "maintenance":  # done when disabled, or when the multimodal manifest carries this version's logs
        if not maintenance_enabled():
            return True
        m = paths.MULTIMODAL / "features/manifest.json"
        if not m.exists():
            return False
        from .maintenance_log import VERSION
        return json.loads(m.read_bytes()).get("maintenance_log", {}).get("version") == VERSION
    m = (paths.MULTIMODAL if name == "multimodal" else paths.MANTIS) / "features/manifest.json"
    if not m.exists():
        return False
    # a manifest from an earlier, narrower run (e.g. Nonastreda only) does not cover a wider one
    content = json.loads(m.read_bytes())
    have = set(content["tools"]) if name == "multimodal" else {f.split("-")[0] for f in content["files"]}
    return set(paths.run_datasets()) <= have


def main(raw=RAW):
    """Each missing stage runs in its own subprocess (DINO and Qwen never share one process's memory)."""
    import subprocess
    import sys

    import wp02.data as wd

    begin = time.monotonic()
    log = {}
    for name in STAGES:
        if done(name):
            print(name, "already complete", flush=True)
            continue
        t = time.monotonic()
        code = subprocess.call([sys.executable, "-B", "-m", "wp09.extract", "--stage", name], cwd=wd.ROOT)
        if code:
            raise SystemExit(f"extraction stage {name} failed (exit {code}); rerun to resume")
        log[name] = time.monotonic() - t
    rel = Release()
    units = {ds: paths.all_units(ds) for ds in paths.run_datasets()}
    out = dict(
        release=rel.root.name, units=units, fit_scope=[], support_scope=[], query_scope=[],
        descriptor_cache=str(paths.descriptor_cache().relative_to(wd.ROOT)).replace("\\", "/"),
        manifests={k: sha(p) for k, p in (
            *((f"descriptors_{ds}", paths.descriptor_cache() / f"{ds}/manifest.json") for ds in paths.run_datasets()),
            ("multimodal", paths.MULTIMODAL / "features/manifest.json"),
            ("mantis", paths.MANTIS / "features/manifest.json"))},
        code={p: sha(wd.ROOT / p) for p in ("wp02/data.py", "wp02/features.py", "wp06/multimodal_features.py",
                                             "wp07_repair/features.py", "wp09/paths.py", "wp09/extract.py",
                                             "wp09/maintenance_log.py")},
        wall_s=log, total_wall_s=time.monotonic() - begin)
    write_json(paths.ROOT / "artifacts/wp09-features.json", out)
    print(json.dumps(out["wall_s"]))


if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser()
    a.add_argument("--stage", choices=STAGES)
    x = a.parse_args()
    if x.stage:
        print(x.stage, f"{stage(x.stage):.0f}s", flush=True)
    else:
        main()
