"""Measured defect fractions following configs/quality.yaml; NaN means unknown."""

import re
import numpy as np


def force_quality(x, t, fs, rails=None):
    x = np.asarray(x)
    t = np.asarray(t)
    if x.shape != (len(t), 3) or fs <= 0 or not np.isfinite(fs):
        raise ValueError("Invalid force acquisition")
    q = np.full(5, np.nan)
    ok = np.isfinite(x)
    if len(t):
        q[0] = 1 - ok.mean()
        q[3] = 1 - ok.any(0).mean()
    if rails is not None and ok.any():
        rails = np.asarray(rails)
        if rails.shape != (3, 2):
            raise ValueError("Each force axis needs a pair of acquisition rails")
        if np.isfinite(rails[ok.any(0)]).all():
            q[1] = ((x <= rails[:, 0]) | (x >= rails[:, 1]))[ok].mean()
    dt = np.diff(t)
    if len(t) > 1 and np.isfinite(dt).all() and (dt > 0).all():
        adjacent = ok[:-1] & ok[1:] & (abs(dt * fs - 1) <= 0.05)[:, None]
        if adjacent.any():
            q[2] = (np.diff(x, axis=0) == 0)[adjacent].mean()
        gaps = np.maximum(0, np.rint(dt[dt * fs > 1.5] * fs) - 1).sum()
        q[4] = gaps / (len(t) + gaps)
    return q


def image_quality(image, box):
    x0, y0, x1, y1 = map(round, box)
    w, h = image.size
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Empty intended ROI")
    clip = (max(0, x0), max(0, y0), min(x1, w), min(y1, h))
    cw = max(0, clip[2] - clip[0])
    ch = max(0, clip[3] - clip[1])
    q = np.array(
        [
            np.nan,
            np.nan,
            np.nan,
            1 - cw * ch / ((x1 - x0) * (y1 - y0)),
            max(0, 1 - min(cw, ch) / 224),
        ]
    )
    if cw and ch:
        lum = np.asarray(image.convert("RGB").crop(clip)) @ np.array(
            [0.299, 0.587, 0.114]
        )
        q[1:3] = [(lum <= 5).mean(), (lum >= 250).mean()]
        if cw >= 8 and ch >= 8:
            blocks = lum[: ch // 8 * 8, : cw // 8 * 8].reshape(ch // 8, 8, cw // 8, 8)
            q[0] = (blocks.std((1, 3)) < 2).mean()
    return q


def report_quality(
    text, axes, token_count, dependencies, source_times, delivery, limit=256
):
    matches = re.findall(r"\b(F[xyz]) ([0-9]+\.[0-9]{3}) N\b", text)
    expected = [a for a, on in zip(("Fx", "Fy", "Fz"), axes, strict=True) if on]
    fields = [a for a, _ in matches]
    if len(source_times) != len(dependencies):
        raise ValueError("Unaligned report ancestry")
    if delivery is not None and any(
        s is not None and s > delivery for s in source_times
    ):
        raise ValueError("Future report source")
    missing = sum(a not in fields for a in expected)
    schema_ok = (
        text
        == "Measured force RMS over complete observed chunks: "
        + ", ".join(f"{a} {v} N" for a, v in matches)
        + "."
    )
    return np.array(
        [
            ((not schema_ok) + sum(fields.count(a) != 1 for a in expected))
            / (1 + len(expected)),
            max(0, token_count - limit) / token_count if token_count else np.nan,
            missing / len(expected) if expected else np.nan,
            np.mean([not k for k in dependencies]) if dependencies else np.nan,
            0.0
            if delivery is not None
            and source_times
            and all(s is not None for s in source_times)
            else np.nan,
        ]
    )
