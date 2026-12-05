"""Pack exactly the raw files the WP01 release references (laptop -> Ruche upload).

  python -B -m wp09.pack_data            # writes D:/Project14/transfer/p14-data.tar.gz (+ .sha256, file list)

Only the datasets in configs/wp09.json run_datasets are packed (Nonastreda alone: about 0.3 GB).

Nonastreda: forces_xyz_raw.mat and the tool photos used as inspections. MATWI: every sensor CSV and
inspection photo used by a pass or inspection event. About 18 GB before compression. Each file's hash
is checked again on Ruche by the extractors against the release (wp01.acquire.verify).
"""

import hashlib
import subprocess
from pathlib import Path

from wp02.data import CLOCK, Release
from . import paths

OUT = Path("D:/Project14/transfer")


def referenced():
    rel, raw = Release(), paths.raw_root()
    files = set()
    for ds in paths.run_datasets():
        base = Path("raw/nonastreda") if ds == "nonastreda" else Path("extracted/matwi")
        for e in rel.read(f"{ds}/{CLOCK[ds]}/inputs.json"):
            if e["source_id"] and (e["kind"] == "inspection" or ds == "matwi"):
                files.add((base / e["source_id"]).as_posix())
        if ds == "nonastreda":
            files.add((base / "forces_xyz_raw.mat").as_posix())
    missing = [f for f in files if not (raw / f).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} referenced raw files missing, e.g. {missing[:3]}")
    return sorted(files)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = referenced()
    listing = OUT / "p14-data-files.txt"
    listing.write_text("\n".join(files) + "\n", encoding="utf8", newline="\n")
    tar = OUT / "p14-data.tar.gz"
    # Relative archive name with cwd=OUT: GNU tar (Git Bash) would read "D:/..." as a remote host.
    subprocess.run(["tar", "-czf", tar.name, "-C", str(paths.raw_root()), "-T", str(listing.resolve())], check=True, cwd=OUT)
    h = hashlib.sha256()
    with tar.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    (OUT / "p14-data.tar.gz.sha256").write_text(f"{h.hexdigest()}  p14-data.tar.gz\n", encoding="utf8", newline="\n")
    print(f"{len(files)} files -> {tar} ({tar.stat().st_size / 2**30:.1f} GB), sha256 {h.hexdigest()}")


if __name__ == "__main__":
    main()
