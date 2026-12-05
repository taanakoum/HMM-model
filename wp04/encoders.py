"""CPU extraction on physically timed, available observations."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from wp01.acquire import sha

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/wp04.json").read_bytes())


def snapshot(kind):
    revision = CFG[kind]["revision"]
    entries = json.loads((ROOT / "REUSE_MANIFEST.json").read_bytes())["entries"]
    files = [
        e
        for e in entries
        if e.get("purpose") == "frozen encoder snapshot"
        and e["encoder_revision"] == revision
    ]
    if not files:
        raise FileNotFoundError(revision)
    for e in files:
        if sha(Path(e["local_path"])) != e["checksum"]:
            raise ValueError("Incompatible local checkpoint component")
    return next(
        Path(e["local_path"]).parent
        for e in files
        if Path(e["local_path"]).name == "model.safetensors"
    )


class Frozen(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.train(False)

    def train(self, mode=True):
        super().train(False)
        return self


def load_encoder(kind):
    path = snapshot(kind)
    if kind == "force":
        from mantis.architecture.version1 import Mantis8M
        from safetensors.torch import load_file

        cfg = json.loads((path / "config.json").read_bytes())
        cfg.pop("debugging", None)
        model = Mantis8M(**cfg)
        state = load_file(str(path / "model.safetensors"), device="cpu")
        # The older published checkpoint predates registration of these fixed
        # config constants as buffers in mantis-tsfm 1.1.0.
        scales = cfg["scalar_scales"] or [10.0**i for i in range(-4, 5)]
        for i in (0, 1):
            name = f"tokgen_unit.scalar_encoders.{i}.scales"
            expected = torch.tensor(scales, dtype=torch.float32)
            torch.testing.assert_close(model.get_buffer(name), expected, atol=0, rtol=0)
            state.setdefault(name, expected)
        model.load_state_dict(state, strict=True)
        return Frozen(model)
    from transformers import AutoModel, AutoTokenizer

    model, info = AutoModel.from_pretrained(
        str(path),
        local_files_only=True,
        output_loading_info=True,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    if any(
        info.get(k)
        for k in ("missing_keys", "mismatched_keys", "error_msgs", "unexpected_keys")
    ):
        raise ValueError(f"Incompatible {kind} weights: {info}")
    if kind == "image":
        return Frozen(model)
    return Frozen(model), AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, padding_side="left"
    )


@dataclass
class Chunks:
    values: torch.Tensor
    axes: np.ndarray
    bins: np.ndarray
    intervals: np.ndarray
    fs: float


def force_chunks(x, times, fs, stop, axes=(True, True, True)):
    """stop is the exclusive as-of sample index within a single recording."""
    x = np.asarray(x)
    t = np.asarray(times)
    axes = np.asarray(axes, dtype=bool)
    if (
        x.shape != (len(t), 3)
        or axes.shape != (3,)
        or not 0 <= stop <= len(t)
        or not np.isfinite(fs)
        or fs <= 0
    ):
        raise ValueError("Invalid force record or native clock")
    t = t[:stop]
    x = x[:stop]
    if not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("Nonmonotone prefix clock")
    duration = CFG["force"]["window_s"]
    chunk = CFG["force"]["chunk_samples"]
    size = round(duration * fs) // chunk * chunk
    grid = np.full((size, 3), np.nan, dtype=np.float32)
    intervals = []
    inds = []
    bins = []
    values = []
    if len(t) and size and axes.any():
        # Grid indices count backwards from the last available sample.
        start = t.searchsorted(t[-1] - size / fs)
        offset = (t[-1] - t[start:]) * fs
        rounded = np.rint(offset)
        good = (abs(offset - rounded) <= 0.05) & (rounded < size)
        idx = size - 1 - rounded[good].astype(int)
        unique, counts = np.unique(idx, return_counts=True)
        grid[idx] = x[start:][good]
        grid[unique[counts > 1]] = np.nan
        for j in range(0, size, chunk):
            a = t[-1] + (1 - size + j) / fs
            b = a + chunk / fs
            age = (size - j - chunk / 2) / fs
            group = min(3, max(0, math.floor(4 * (duration - age) / duration)))
            for c in np.flatnonzero(axes):
                v = grid[j : j + chunk, c]
                if np.isfinite(v).all():
                    values.append(v)
                    inds.append(c)
                    bins.append(group)
                    intervals.append((a, b))
    return Chunks(
        torch.from_numpy(np.array(values, dtype=np.float32).reshape(-1, 1, chunk)),
        np.asarray(inds, int),
        np.asarray(bins, int),
        np.asarray(intervals, float).reshape(-1, 2),
        float(fs),
    )


@torch.inference_mode()
def force_tokens(encoder, chunks):
    out = torch.zeros(3, 4, 256)
    count = torch.zeros(3, 4, dtype=torch.int64)
    if len(chunks.values):
        emb = torch.cat([encoder.backbone(v) for v in chunks.values.split(16)])
        if emb.shape != (len(chunks.values), 256):
            raise ValueError("Mantis representation width mismatch")
        for c in range(3):
            for b in range(4):
                idx = (chunks.axes == c) & (chunks.bins == b)
                if idx.any():
                    out[c, b] = emb[idx].mean(0)
                    count[c, b] = int(idx.sum())
    return out, count


def image_transform(im, roi=None):
    w, h = im.size
    if roi is None:
        side = min(w, h)
        cx, cy = w / 2, h / 2
    else:
        x0, y0, x1, y1 = roi
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("Invalid tool ROI")
        side = math.ceil(max(x1 - x0, y1 - y0) * 256 / 224) + 2
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if side > min(w, h):
        raise ValueError("Source frame cannot preserve requested tool ROI")
    left = min(w - side, max(0, round(cx - side / 2)))
    top = min(h - side, max(0, round(cy - side / 2)))
    box = (left, top, left + side, top + side)
    margin = side / 16
    visible = (left + margin, top + margin, left + side - margin, top + side - margin)
    if roi and (
        visible[0] > roi[0]
        or visible[1] > roi[1]
        or visible[2] < roi[2]
        or visible[3] < roi[3]
    ):
        raise ValueError("Center crop cuts the declared ROI")
    img = (
        im.convert("RGB")
        .crop(box)
        .resize((256, 256), Image.Resampling.BICUBIC)
        .crop((16, 16, 240, 240))
    )
    tensor = (
        torch.from_numpy(np.asarray(img, dtype=np.float32).copy()).permute(2, 0, 1)
        / 255
    )
    mean = tensor.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    sd = tensor.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    return (tensor - mean) / sd, visible


def spatial_pool(hidden):
    if hidden.ndim != 3 or hidden.shape[1:] != (257, 384):
        raise ValueError("Expected CLS and 16x16 non-register spatial patches")
    grid = hidden[:, 1:].reshape(-1, 2, 8, 4, 4, 384).mean((2, 4)).reshape(-1, 8, 384)
    return torch.cat((hidden[:, :1], grid), 1)


@torch.inference_mode()
def image_tokens(encoder, pixels):
    if not len(pixels):
        return torch.empty(0, 9, 384)
    return spatial_pool(encoder.backbone(pixel_values=pixels).last_hidden_state)


def last_valid(hidden, mask):
    positions = torch.arange(mask.shape[-1], device=mask.device).expand_as(mask)
    last = positions.masked_fill(~mask.bool(), -1).amax(-1)
    if (last < 0).any():
        raise ValueError("An empty report has no embedding")
    return F.normalize(
        hidden[torch.arange(len(last), device=mask.device), last].float(), dim=-1
    )[:, None]


@torch.inference_mode()
def text_tokens(encoder, tokenizer, reports, side="left"):
    if side not in ("left", "right"):
        raise ValueError("Unsupported padding")
    ids = [i for i, s in enumerate(reports) if s and s.strip()]
    out = torch.zeros(len(reports), 1, 1024)
    lengths = torch.zeros(len(reports), dtype=torch.long)
    if ids:
        text = [reports[i] for i in ids]
        raw = tokenizer(text, truncation=False, padding=False)
        lengths[ids] = torch.tensor([len(x) for x in raw["input_ids"]])
        tokens = tokenizer(
            text,
            truncation=True,
            max_length=256,
            padding=True,
            padding_side=side,
            return_tensors="pt",
        )
        h = encoder.backbone(**tokens, use_cache=False).last_hidden_state
        out[ids] = last_valid(h, tokens["attention_mask"])
    return out, lengths


def force_report(chunks):
    fields = []
    for c, name in enumerate(("Fx", "Fy", "Fz")):
        v = chunks.values[chunks.axes == c]
        if len(v):
            fields.append(f"{name} {v.double().square().mean().sqrt().item():.3f} N")
    return (
        "Measured force RMS over complete observed chunks: " + ", ".join(fields) + "."
        if fields
        else ""
    )
