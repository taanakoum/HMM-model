"""Acquire real source-development image and causal report embeddings on CPU."""

import json
import math
import time

import numpy as np
import torch
from PIL import Image
from wp01.acquire import sha, write_json
from wp02.data import CLOCK, Release, load_series
from wp04.encoders import (
    CFG as ENCODERS,
    image_tokens,
    image_transform,
    load_encoder,
    text_tokens,
)
from wp04.run import RAW
from wp06.real_development import CACHE
from wp06.run import ROOT

OUT = ROOT / "artifacts/real-multimodal-history"
CONFIG = ROOT / "configs/real-multimodal-history.json"
CFG = json.loads(CONFIG.read_bytes())


def report_text(log_rms):
    fields = []
    for axis, x in zip(("Fx", "Fy", "Fz"), log_rms, strict=True):
        if np.isfinite(x):
            rms = max(0, math.exp(float(x)) - 1e-6)
            if rms < 0.001:
                band = "below 0.001"
            else:
                exp = math.floor(math.log10(rms))
                band = f"from {10.0**exp:g} to below {10.0 ** (exp + 1):g}"
            fields.append(f"{axis} {band} N")
    return (
        "Measured trailing-window force RMS: " + ", ".join(fields) + "."
        if fields
        else ""
    )


def canonical(ds):
    rel = Release()
    units = rel.read(ds + "/folds.json")[0]["train"]
    events = rel.read(f"{ds}/{CLOCK[ds]}/inputs.json")
    return {u: [e for e in events if e["tool"] == u] for u in units}


def main():
    start = time.monotonic()

    def budget():
        if time.monotonic() - start > CFG["extract_cap_s"]:
            raise TimeoutError("Extraction budget exhausted")

    torch.set_num_threads(CFG["threads"])
    folder = OUT / "features"
    folder.mkdir(parents=True, exist_ok=True)
    meta = {}
    encoder = load_encoder("image")
    phrases = set()
    rel = Release()
    for ds in CLOCK:
        directory = RAW / (
            "raw/nonastreda" if ds == "nonastreda" else "extracted/matwi"
        )
        crops = (
            {}
            if ds == "nonastreda"
            else {
                f"Set{int(r[''].split()[-1]):02}": tuple(map(int, r["crop"].split(",")))
                for r in rel.read("matwi/set-metadata.json")
            }
        )
        meta[ds] = {}
        for u, events in canonical(ds).items():
            cache = CACHE / ds
            assert (
                sha(cache / (u + ".npz"))
                == json.loads((cache / "manifest.json").read_bytes())["sha256"][u]
            )
            series = load_series(cache, [u])[u]
            reports = {
                str(e): report_text(a[:, 1])
                for e, a, h in zip(
                    series.ids, series.absolute, series.force_hash, strict=True
                )
                if h and np.isfinite(a[:, 1]).any()
            }
            phrases.update(reports.values())
            images = [e for e in events if e["kind"] == "inspection" and e["source_id"]]
            batches = []
            for i in range(0, len(images), 8):
                budget()
                pixels = []
                for e in images[i : i + 8]:
                    p = directory / e["source_id"]
                    if sha(p) != e["source_hash"]:
                        raise ValueError("Raw image hash mismatch")
                    with Image.open(p) as im:
                        pix, _ = image_transform(im, crops.get(u))
                    pixels.append(pix)
                batches.append(image_tokens(encoder, torch.stack(pixels)).cpu().numpy())
            file = folder / f"{ds}-{u}.npz"
            np.savez_compressed(
                file,
                tokens=np.concatenate(batches),
                events=np.array([e["event_id"] for e in images]),
                hashes=np.array([e["source_hash"] for e in images]),
            )
            meta[ds][u] = dict(
                file=file.name, sha256=sha(file), images=len(images), reports=reports
            )
        print(ds, "images complete", flush=True)
    del encoder
    enc, tok = load_encoder("text")
    strings = sorted(phrases)
    pieces = []
    for i in range(0, len(strings), 8):
        budget()
        x, _ = text_tokens(enc, tok, strings[i : i + 8])
        pieces.append(x.numpy())
    file = folder / "reports.npz"
    np.savez_compressed(file, text=strings, tokens=np.concatenate(pieces))
    budget()
    write_json(
        folder / "manifest.json",
        dict(
            protocol=sha(CONFIG),
            release=rel.root.name,
            image_revision=ENCODERS["image"]["revision"],
            text_revision=ENCODERS["text"]["revision"],
            tools=meta,
            text_sha256=sha(file),
            phrases=len(strings),
            wall_s=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    main()
