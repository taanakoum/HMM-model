"""Maintenance-log report text (IT-006): the text modality carries NEW information, causally and label-free.

The reviewed reports were one sentence derived from the same pass's force RMS bands (wp06.multimodal_features
.report_text), so the text modality was nearly redundant with force. A maintenance-log entry at pass end i keeps that
force sentence and adds what a machinist logs:
  * pass count and cumulative cutting time (the exposure clock, as the model already sees it);
  * the PREVIOUS pass's chips (brightness, dark discolouration, saturation, edge density) and workpiece surface
    (texture energy, grey-level spread, brightness) from the chip and workpiece photos, relative to the tool's own
    first passes (median of released photos at operations <= 4).
Chip and workpiece photos are never used elsewhere by the model and never by the labels (flank wear is graded on the
tool photos). Causality: a photo is released by its pass's inspection event, so the entry at pass end i can only use
passes whose inspection precedes it (i - 1 and earlier); the reference uses released early passes only. No tool or
run identifier, no wear value, no label, no endpoint ever enters a log. Lab evidence (rca_analysis/tool_lab/chip_work.py,
fold-0 inner rotations): the lagged photo statistics improve wear estimation (R2 0.62 -> 0.75, 8/8 tools) and RUL
(763 -> 554 s); permuting them across tools removes the RUL gain.

Datasets without chip/workpiece photos (MATWI) get the force sentence plus the pass/time sentence.
Extraction: wp09.extract stage 'maintenance' rewrites the multimodal manifest's reports and re-embeds them with the
pinned Qwen encoder (configs/wp09.json maintenance_log.enabled).
"""

import json
import math

import numpy as np

from wp01.acquire import sha, write_json

STATS = ("chip_brightness", "chip_dark_fraction", "chip_saturation", "chip_edges",
         "work_texture", "work_grey_sd", "work_brightness")
Q = 4  # reference opportunities: the tool's first 4 logical operations (contract 17.2)
VERSION = "maintenance-log-v1"
FORBIDDEN = ("wear", "um ", "µm", "rul", "remaining", "endpoint", "dull", "failure", "label")  # never in a log


def photo_stats(chip_path, work_path):
    """7 statistics of one pass's chip photo (4) and workpiece photo (3); NaN where a photo is missing."""
    from PIL import Image

    out = np.full(len(STATS), np.nan)
    if chip_path is not None and chip_path.exists():
        with Image.open(chip_path) as im:
            hsv = np.asarray(im.convert("HSV").resize((256, 256)), float) / 255
            g = np.asarray(im.convert("L").resize((256, 256)), float) / 255
        gx, gy = np.abs(np.diff(g, axis=1)), np.abs(np.diff(g, axis=0))
        out[:4] = (hsv[..., 2].mean(), float((hsv[..., 2] < .25).mean()), hsv[..., 1].mean(),
                   float(((gx[:-1] + gy[:, :-1]) > .1).mean()))
    if work_path is not None and work_path.exists():
        with Image.open(work_path) as im:
            g = np.asarray(im.convert("L").resize((256, 256)), float) / 255
        out[4:] = (float((np.abs(np.diff(g, axis=1))[:-1] + np.abs(np.diff(g, axis=0))[:, :-1]).mean()), g.std(),
                   g.mean())
    return out


def _pct(cur, ref):
    if not (np.isfinite(cur) and np.isfinite(ref)) or abs(ref) < 1e-9:
        return None
    return 100.0 * (cur - ref) / abs(ref)


def _rel(cur, ref):
    p = _pct(cur, ref)
    return "unchanged" if p is not None and abs(p) < 0.5 else (f"{p:+.0f}%" if p is not None else "n/a")


def _grade(change, small, mid, big, up, down):
    """Machinist's graded wording of a change (relative % or points): similar / slightly / plain / much."""
    if change is None or not np.isfinite(change):
        return None
    a = abs(change)
    if a < small:
        return "similar to"
    word = up if change > 0 else down
    return (f"slightly {word} than" if a < mid else f"{word} than" if a < big else f"much {word} than")


def describe_words(prev, ref):
    """Graded-word sentences (no numbers): language-model embeddings separate words far better than numbers."""
    parts = []
    if np.isfinite(prev[:4]).any() and ref is not None and np.isfinite(ref[:4]).any():
        g = [_grade(_pct(prev[0], ref[0]), 5, 20, 50, "brighter", "darker"),
             _grade(None if not np.isfinite(prev[1] - ref[1]) else 100 * (prev[1] - ref[1]), 2, 5, 15,
                    "more discoloured", "less discoloured"),
             _grade(_pct(prev[2], ref[2]), 5, 20, 50, "more saturated", "less saturated"),
             _grade(_pct(prev[3], ref[3]), 5, 20, 50, "more fragmented", "less fragmented")]
        names = ("in colour", "in discolouration", "in saturation", "in shape")
        bits = [f"{w} the first passes {n}" if w == "similar to" else f"{w} in the first passes"
                for w, n in zip(g, names) if w]
        if bits:
            parts.append("Chips from the previous pass are " + "; ".join(bits) + ".")
    elif np.isfinite(prev[:4]).any():
        parts.append("Chips from the previous pass logged; first-pass reference not complete.")
    if np.isfinite(prev[4:]).any() and ref is not None and np.isfinite(ref[4:]).any():
        g = [_grade(_pct(prev[4], ref[4]), 5, 20, 50, "rougher", "smoother"),
             _grade(_pct(prev[5], ref[5]), 5, 20, 50, "more uneven", "more even"),
             _grade(_pct(prev[6], ref[6]), 5, 20, 50, "brighter", "darker")]
        bits = [f"{w} after the first passes" for w in g if w]
        if bits:
            parts.append("The workpiece surface after the previous pass is " + "; ".join(bits) + ".")
    elif np.isfinite(prev[4:]).any():
        parts.append("Workpiece surface after the previous pass logged; first-pass reference not complete.")
    return " ".join(parts) if parts else "No chip or workpiece photo usable for the previous pass."


def describe(prev, ref):
    """Sentences for the previous pass's chips and surface, relative to the tool's first passes when available."""
    parts = []
    if np.isfinite(prev[:4]).any():
        if ref is not None and np.isfinite(ref[:4]).any():
            parts.append(f"Chips from the previous pass: brightness {_rel(prev[0], ref[0])}, dark discolouration "
                         f"{prev[1] * 100:.0f}% of the image ({(prev[1] - ref[1]) * 100:+.0f} points), saturation "
                         f"{_rel(prev[2], ref[2])}, edge density {_rel(prev[3], ref[3])} versus the first passes.")
        else:
            parts.append(f"Chips from the previous pass: dark discolouration {prev[1] * 100:.0f}% of the image; "
                         f"first-pass reference not complete.")
    if np.isfinite(prev[4:]).any():
        if ref is not None and np.isfinite(ref[4:]).any():
            parts.append(f"Workpiece surface after the previous pass: texture energy {_rel(prev[4], ref[4])}, "
                         f"grey-level spread {_rel(prev[5], ref[5])}, brightness {_rel(prev[6], ref[6])} versus the "
                         f"first passes.")
        else:
            parts.append("Workpiece surface after the previous pass logged; first-pass reference not complete.")
    return " ".join(parts) if parts else "No chip or workpiece photo usable for the previous pass."


STYLES = {"numbers": describe, "words": describe_words}


def tool_logs(events, force_text, photos=None, style="numbers"):
    """events: one tool's ordered input events; force_text: {pass-end event_id: the reviewed force sentence} for the
    passes that get a report (force present); photos: {run/block id: STATS array} or None (no chip/work photos);
    style: 'words' (graded words) or 'numbers'. Returns {pass-end event_id: log text}."""
    describe_fn = STYLES[style]
    released, pending, out, n = [], {}, {}, 0
    for e in events:
        rid = e["event_id"].split("/")[0]
        if e["kind"] == "pass_end":
            n += 1
            if e["event_id"] in force_text:
                parts = [force_text[e["event_id"]], f"Maintenance log: pass {n}, cumulative cutting time "
                                                    f"{float(e['tau_s']):.0f} s."]
                if photos is not None:
                    early = [s for op, s in released if op <= Q and np.isfinite(s).any()]
                    with np.errstate(all="ignore"):
                        ref = np.nanmedian(np.stack(early), 0) if early else None
                    parts.append(describe_fn(released[-1][1], ref) if released else
                                 "No chip or workpiece photo logged yet.")
                out[e["event_id"]] = " ".join(p for p in parts if p)
            pending[rid] = int(e["operation"])
        elif e["kind"] == "inspection" and photos is not None and rid in pending and rid in photos:
            released.append((pending.pop(rid), photos[rid]))  # released at its own inspection, after its pass end
    return out


def tool_photos(ds, events, raw):
    """{run/block id: STATS} for a tool's passes, every photo verified against the raw dataset MANIFEST (Nonastreda)."""
    if ds != "nonastreda":
        return None
    files = json.loads((raw / "MANIFEST.json").read_bytes())["files"]
    out = {}
    for e in events:
        if e["kind"] != "pass_end":
            continue
        rid = e["event_id"].split("/")[0]
        paths = {}
        for kind, ext in (("chip", "jpg"), ("work", "png")):
            p, key = raw / kind / f"{rid}.{ext}", f"{kind}/{rid}.{ext}"
            if p.exists() and key in files:
                if sha(p) != files[key]["sha256"]:
                    raise ValueError(f"{key} differs from the dataset MANIFEST")
                paths[kind] = p
        out[rid] = photo_stats(paths.get("chip"), paths.get("work"))
    return out


def rewrite_reports(config=None):
    """Extraction stage: replace the multimodal manifest's reports with maintenance logs and re-embed them.
    config: the maintenance_log section (default: read from configs/wp09.json)."""
    import wp02.data as wd
    import wp04.encoders as we
    from wp06.multimodal_features import report_text

    from . import paths

    load_series, load_encoder, text_tokens = wd.load_series, we.load_encoder, we.text_tokens
    cfg = config if config is not None else \
        json.loads((paths.ROOT / "configs/wp09.json").read_bytes()).get("maintenance_log", {})
    folder = paths.MULTIMODAL / "features"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if not cfg.get("enabled"):
        print("maintenance log disabled; reports unchanged", flush=True)
        return manifest
    cache = paths.descriptor_cache()
    strings = set()
    for ds, tools in manifest["tools"].items():
        raw = paths.raw_root() / ("raw/nonastreda" if ds == "nonastreda" else "extracted/matwi")
        events = paths.canonical_all(ds)
        series = load_series(cache / ds, list(tools))
        for u, rec in tools.items():
            s = series[u]
            force = {str(e): report_text(a[:, 1]) for e, a, h in zip(s.ids, s.absolute, s.force_hash, strict=True)
                     if h and np.isfinite(a[:, 1]).any()}
            if set(force) != set(rec["reports"]) or any(force[e] != rec["reports"][e] for e in force):
                raise ValueError(f"{ds} {u}: reports do not match the reviewed force sentences")
            logs = tool_logs(events[u], force, tool_photos(ds, events[u], raw), style=cfg.get("style", "numbers"))
            bad = [t for t in logs.values() if any(w in t.lower() for w in FORBIDDEN)]
            if bad:
                raise ValueError(f"{ds} {u}: a log contains a forbidden word: {bad[0]}")
            rec["reports"] = logs
            strings.update(logs.values())
    enc, tok = load_encoder("text")
    strings = sorted(strings)
    pieces = []
    for i in range(0, len(strings), 8):
        x, lengths = text_tokens(enc, tok, strings[i:i + 8])
        if int(lengths.max()) > 256:
            raise ValueError("a maintenance log exceeds the 256-token report budget")
        pieces.append(x.numpy())
    np.savez_compressed(folder / "reports.npz", text=strings, tokens=np.concatenate(pieces))
    manifest.update(text_sha256=sha(folder / "reports.npz"), phrases=len(strings),
                    maintenance_log=dict(version=VERSION, style=cfg.get("style", "numbers"),
                                         code_sha256=sha(paths.ROOT / "wp09/maintenance_log.py")))
    write_json(folder / "manifest.json", manifest)
    print(f"maintenance logs: {len(strings)} distinct entries re-embedded", flush=True)
    return manifest
