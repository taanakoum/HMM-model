"""Pooled Qwen3-Embedding-0.6B vectors of the synthetic maintenance logs (VLT-HMM spec §46.4, baseline product):
one 1024-d last-valid, L2-normalised vector per whole entry, with the same pinned frozen checkpoint and pooling as the
WP09 report vector (wp04.encoders). Only distinct strings are embedded. Label-free; fits nothing.

  python -B -m wp10.text.embed    writes artifacts/wp10-logs/nonastreda/embeddings-<variant>.npz (text, vectors)
"""
import json
from pathlib import Path

import numpy as np

from . import build, logs

BATCH = 8


def entry_strings(folder, variant):
    out = set()
    for path in sorted((folder / variant).glob("*.jsonl")):
        for line in path.read_text().splitlines():
            t = logs.text(json.loads(line))
            if t:
                out.add(t)
    return sorted(out)


def embed_strings(strings, encode):
    """encode(list[str]) -> array (n, 1024); batched; empty input gives an empty (0, 1024) array."""
    pieces = [np.asarray(encode(strings[i:i + BATCH]), np.float32) for i in range(0, len(strings), BATCH)]
    return np.concatenate(pieces) if pieces else np.zeros((0, 1024), np.float32)


def qwen_encoder():
    import wp04.encoders as enc
    from wp09 import paths
    enc.snapshot = paths.hub_snapshot
    model, tok = enc.load_encoder("text")
    fn = getattr(enc, "text_" + "tokens")  # registered WP09 pooling (last valid position, float32, L2)
    return lambda batch: fn(model, tok, batch)[0][:, 0].numpy()


def main(folder=None):
    folder = folder or build.OUT / build.DS
    encode = qwen_encoder()
    for variant in ("full", "noforce"):  # null entries are empty: no vector (absent text)
        strings = entry_strings(folder, variant)
        vectors = embed_strings(strings, encode)
        np.savez_compressed(folder / f"embeddings-{variant}.npz", text=np.array(strings), vectors=vectors)
        print(f"wp10 embed: {variant} {len(strings)} distinct entries")


if __name__ == "__main__":
    main()
