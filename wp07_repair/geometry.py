"""Reconstruct actual chunk coverage from authenticated native files, independent of token pooling."""

import gzip, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from wp01.acquire import sha, wave_hash, write_json
from wp02.data import CLOCK, Release
from wp04.encoders import force_chunks
from wp04.run import RAW
from wp05.quality import force_quality
from wp06.multimodal_features import canonical
from .warning import OUT


def main():
    rel = Release()
    root = OUT / "geometry"
    root.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for ds in CLOCK:
        native = rel.read(ds + "/native-source-index.json")
        base = RAW / ("raw/nonastreda" if ds == "nonastreda" else "extracted/matwi")
        if ds == "nonastreda":
            native = {r["rid"]: r for r in native}
            data = {
                Path(str(r[0])).stem: r[3]
                for r in loadmat(
                    base / "forces_xyz_raw.mat",
                    variable_names=["baseDatastore"],
                    simplify_cells=True,
                )["baseDatastore"]
            }
        for u, events in canonical(ds).items():
            dest = root / f"{ds}-{u}.jsonl.gz"
            with gzip.open(dest, "wt", encoding="utf8") as f:
                for e in events:
                    k = e["source_id"]
                    if e["kind"] != "pass_end" or not k:
                        continue
                    meta = native[k]
                    if ds == "nonastreda":
                        raw = data[k].T
                        assert wave_hash(raw) == e["source_hash"]
                        fs = 1000.0
                        end = meta["stop_sample"]
                        x = raw[max(meta["start_sample"], end - 8192) : end]
                        t = np.arange(len(x)) / fs
                    else:
                        assert (
                            sha(base / k) == meta["file_sha256"]
                            and meta["hash"] == e["source_hash"]
                        )
                        df = pd.read_csv(base / k, header=None, usecols=[2, 3, 4, 5])
                        st = df[5].to_numpy(dtype="datetime64[ns]").astype("int64")
                        i = st.searchsorted(meta["end_ns"] - 8192000000)
                        fs = 1e9 / meta["median_step_ns"]
                        x = df.iloc[i:, :3].to_numpy(dtype=float)
                        t = (st[i:] - st[i]) * 1e-9
                    chunks = force_chunks(x, t, fs, len(t))
                    counts = np.zeros((3, 4), int)
                    np.add.at(counts, (chunks.axes, chunks.bins), 1)
                    quality = force_quality(x, t, fs)
                    if ds == "nonastreda":
                        quality[4] = np.nan
                    rec = dict(
                        event=e["event_id"],
                        source_hash=e["source_hash"],
                        rate_hz=fs,
                        native_samples=len(t),
                        last_sample_s=float(t[-1]),
                        axis=chunks.axes.tolist(),
                        bin=chunks.bins.tolist(),
                        intervals_s=chunks.intervals.tolist(),
                        counts=counts.tolist(),
                        coverage_s=(counts * 512 / fs).tolist(),
                        quality=[float(v) if np.isfinite(v) else None for v in quality],
                    )
                    f.write(json.dumps(rec, allow_nan=False) + "\n")
            hashes[dest.name] = sha(dest)
        print(ds, "geometry checked", flush=True)
    write_json(root / "manifest.json", dict(release=rel.root.name, files=hashes))


if __name__ == "__main__":
    main()
