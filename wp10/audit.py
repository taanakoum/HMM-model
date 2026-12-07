"""VLT-HMM Milestone 1: read-only dataset audit of Nonastreda (spec §2, §7.5, §39.1). Fits nothing, changes nothing.

Computes from the raw files, the locked WP01 release and the label-free WP09 caches the facts that the code does not
determine: folder contents, ids per tool, image resolutions and embedded timestamps, the force MAT layout, recording
durations, availability patterns, the report-text origin, and the target and censoring semantics.

Labels (labels.csv, labels_reg.csv, release targets) are read only to describe target construction: field names,
label vocabularies, endpoint kinds and which tools reach "dulled". No label or target value is written. No forecast, model, split or selection uses this output. Outer-test result files are never read.

  python -B -m wp10.audit      writes artifacts/wp10/audit/manifest.json (also called by wp09.diagnose)
"""
import csv
import json
import re
import statistics as st
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/wp10/audit/manifest.json"
DS = "nonastreda"
RID = re.compile(r"(T[1-9]\d*)R([1-9]\d*)B([1-4])")
TOOL_PATTERN = re.compile(r"\bT\d+\b|\btool\s*\d+", re.I)
FUTURE_WORDS = re.compile(r"dull|fail|wear|remaining|rul|life|end|broken|chip|sharp|used", re.I)


def describe(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not values:
        return None
    return dict(n=len(values), min=min(values), median=st.median(values), max=max(values))


def section(out, name, fn):
    try:
        out[name] = fn()
    except Exception as e:  # noqa: BLE001 - an audit records what failed and keeps going
        out[name] = dict(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])


def raw_files(raw):
    folders = {}
    for sub in sorted(p for p in raw.iterdir() if p.is_dir()):
        names = sorted(p.name for p in sub.iterdir() if p.is_file())
        ids = [RID.fullmatch(Path(n).stem) for n in names]
        per_tool = Counter(m[1] for m in ids if m)
        folders[sub.name] = dict(files=len(names), extensions=dict(Counter(Path(n).suffix for n in names)),
                                 unparsed=[n for n, m in zip(names, ids) if not m][:10], per_tool=dict(sorted(per_tool.items())),
                                 id_set_sha=_sha(sorted(Path(n).stem for n in names)))
    top = sorted(p.name for p in raw.iterdir() if p.is_file())
    same = len({f["id_set_sha"] for f in folders.values()}) == 1
    return dict(root=str(raw), top_level_files=top, folders=folders, folders_share_identical_id_sets=same)


def _sha(items):
    import hashlib
    return hashlib.sha256("\n".join(items).encode()).hexdigest()[:16]


def images(raw):
    from PIL import Image
    out = {}
    for sub in ("tool", "chip", "work"):
        folder = raw / sub
        if not folder.is_dir():
            continue
        sizes, modes, exif_time, exif_any = Counter(), Counter(), 0, 0
        examples = []
        files = sorted(p for p in folder.iterdir() if p.is_file())
        for p in files:
            with Image.open(p) as im:
                sizes[f"{im.width}x{im.height}"] += 1
                modes[im.mode] += 1
                ex = im.getexif() if hasattr(im, "getexif") else {}
                if ex:
                    exif_any += 1
                    if any(k in ex for k in (306, 36867, 36868)):
                        exif_time += 1
                        if len(examples) < 3:
                            examples.append({p.name: str(ex.get(306) or ex.get(36867))})
        out[sub] = dict(files=len(files), sizes=dict(sizes), modes=dict(modes), with_exif=exif_any,
                        with_exif_datetime=exif_time, exif_datetime_examples=examples)
    return out


def force_mat(raw):
    from scipy.io import loadmat
    m = loadmat(raw / "forces_xyz_raw.mat", simplify_cells=False)
    keys = [k for k in m if not k.startswith("__")]
    ds = m["baseDatastore"]
    rows = ds.shape[0] if ds.ndim else 0
    field_types = []
    first = ds[0]
    for j, v in enumerate(first):
        a = np.asarray(v)
        field_types.append(dict(index=j, dtype=str(a.dtype), shape=list(a.shape),
                                example=(str(a.ravel()[0])[:60] if a.size and a.dtype.kind in "USO" else None)))
    per_tool = defaultdict(list)
    nan_rows, axes = 0, Counter()
    row2 = Counter()
    for r in ds:
        rid = Path(str(np.asarray(r[0]).ravel()[0])).stem
        x = np.asarray(r[3], dtype=float).T
        axes[x.shape[1] if x.ndim == 2 else -1] += 1
        if not np.isfinite(x).all():
            nan_rows += 1
        mt = RID.fullmatch(rid)
        per_tool[mt[1] if mt else "?"].append(x.shape[0])
        row2[str(np.asarray(r[2]).dtype) + ":" + str(np.asarray(r[2]).shape)] += 1
    return dict(variables=keys, rows=int(rows), row_fields=field_types, row2_kinds=dict(row2), axes_per_row=dict(axes),
                rows_with_nonfinite=nan_rows,
                samples_per_row_at_1000Hz_s={u: describe([n / 1000 for n in v]) for u, v in sorted(per_tool.items())},
                rows_per_tool={u: len(v) for u, v in sorted(per_tool.items())})


def labels(raw):
    def read(name):
        with open(raw / name, newline="") as f:
            return list(csv.DictReader(f))
    lab, reg = read("labels.csv"), read("labels_reg.csv")
    by_tool = defaultdict(Counter)
    for r in lab:
        m = RID.fullmatch(Path(r["id"]).stem)
        by_tool[m[1] if m else "?"][r["image_label"]] += 1
    cols = {}
    for c in reg[0]:
        if c == "id":
            continue
        vals = []
        for r in reg:
            try:
                vals.append(float(r[c]))
            except (TypeError, ValueError):
                pass
        cols[c] = dict(numeric=len(vals), missing=len(reg) - len(vals))  # values not summarized: wear labels of all tools
    return dict(labels_csv=dict(rows=len(lab), columns=list(lab[0]), image_label_counts_all=dict(Counter(r["image_label"] for r in lab)),
                                tools_with_dulled=sorted(u for u, c in by_tool.items() if c.get("dulled")),
                                tool_label_values=sorted({r["tool_label"] for r in lab})[:10]),
                labels_reg_csv=dict(rows=len(reg), columns=list(reg[0]), column_summaries=cols,
                                    used_by_code="no (only id-set equality, wp01/acquire.py:67-77)"))


def release():
    from wp02.data import CLOCK, Release
    rel = Release()
    clock = CLOCK[DS]
    src = rel.read(f"{DS}/native-source-index.json")
    inputs = rel.read(f"{DS}/{clock}/inputs.json")
    targets = rel.read(f"{DS}/{clock}/targets.json")
    folds = rel.read(f"{DS}/folds.json")
    ctx = rel.read(f"{DS}/physical-context.json")
    recs = src if isinstance(src, list) else src.get("records", src)
    per_tool = defaultdict(lambda: dict(records=0, force_usable=0, durations=[], timing=Counter()))
    for r in recs:
        t = per_tool[r["tool"]]
        t["records"] += 1
        t["force_usable"] += bool(r.get("force_usable"))
        t["durations"].append(r.get("duration_s"))
        t["timing"][r.get("timing_method")] += 1
    ev = inputs if isinstance(inputs, list) else inputs.get("events", inputs.get("inputs", []))
    kinds = defaultdict(Counter)
    order_ok, dt_neg, source_missing = True, 0, Counter()
    last = {}
    for e in ev:
        u = e.get("tool")
        kinds[u][e.get("kind") or e.get("type")] += 1
        tau = e.get("tau_s", e.get("elapsed_s"))
        if tau is not None:
            if u in last and tau < last[u]:
                order_ok = False
                dt_neg += 1
            last[u] = tau
        if not e.get("source_id"):
            source_missing[(u, e.get("kind") or e.get("type"))] += 1
    lm = targets["landmarks"]
    tails = targets["tails"]
    test_tools = [u for f in folds for u in f["test"]]
    return dict(
        clock=clock, sources_per_tool={u: dict(records=v["records"], force_usable=v["force_usable"],
                                               pass_duration_s=describe(v["durations"]), timing=dict(v["timing"]))
                                       for u, v in sorted(per_tool.items())},
        events_per_tool={u: dict(c) for u, c in sorted(kinds.items())},
        event_fields=sorted(ev[0]) if ev else [], chronological_per_tool=order_ok, negative_intervals=dt_neg,
        events_without_source={f"{u}|{k}": n for (u, k), n in sorted(source_missing.items())},
        landmark_fields=sorted(lm[0]) if lm else [],
        endpoint_kinds=dict(Counter(t["endpoint_kind"] for t in tails)),
        declaration_basis=sorted({str(t.get("declaration_basis")) for t in tails}),
        # no lifetime, gap or target values: they include outer-test tools (read only inside a milestone)
        tail_fields=sorted(tails[0]) if tails else [],
        folds=[dict(fold=f["fold"], test=f["test"], train=f["train"], inner=[i["validation"] for i in f["inner"]]) for f in folds],
        every_tool_tested_once=sorted(test_tools) == sorted(per_tool) and len(test_tools) == len(set(test_tools)),
        physical_context=ctx,
    )


def availability_and_text():
    from wp02.data import load_series
    from wp06.multimodal_features import report_text
    from wp09 import paths
    tools = sorted(p.stem for p in paths.descriptor_cache().joinpath(DS).glob("T*.npz"))
    series = load_series(paths.descriptor_cache() / DS, tools)
    avail, phrases, mismatch = {}, Counter(), 0
    for u, s in series.items():
        force = s.force_hash != ""
        new_image = np.r_[True, s.image_new_operation[1:] != s.image_new_operation[:-1]] & (s.image_hash != "")
        texts = []
        for i in range(len(s.ids)):
            t = report_text(s.absolute[i][:, 1]) if force[i] else ""
            texts.append(t)
            phrases[t] += 1
        avail[u] = dict(pass_end_events=int(len(s.ids)), with_force=int(force.sum()), with_text=int(sum(bool(t) for t in texts)),
                        text_without_force=int(sum(bool(t) and not f for t, f in zip(texts, force))),
                        pass_ends_with_new_photo=int(new_image.sum()))
    stored = None
    rep = paths.MULTIMODAL / "features" / "reports.npz"
    if rep.exists():
        with np.load(rep, allow_pickle=False) as z:
            stored = set(str(x) for x in z["text"])
        mismatch = len({p for p in phrases if p} - stored)
    distinct = [p for p in phrases if p]
    return dict(
        availability=avail,
        text=dict(distinct_phrases=len(distinct), examples=distinct[:5],
                  recomputed_from_force_descriptor_equals_cache=(mismatch == 0 if stored is not None else None),
                  phrases_not_in_cache=mismatch,
                  contains_tool_identifier=sum(bool(TOOL_PATTERN.search(p)) for p in distinct),
                  contains_outcome_or_lifetime_words=sorted({w.lower() for p in distinct for w in FUTURE_WORDS.findall(p)}),
                  numbers_in_text=sorted({n for p in distinct for n in re.findall(r"\d[\d.e+-]*", p)})[:30],
                  origin="wp06/multimodal_features.py:28-43 report_text(log RMS per axis of the current 8.192 s force window)"),
    )


def run():
    from wp09 import paths
    paths.use_all_tool_caches()
    raw = paths.raw_root() / "raw" / DS
    out = dict(dataset=DS, note="read-only audit; labels only aggregated for target construction")
    section(out, "raw_files", lambda: raw_files(raw))
    section(out, "images", lambda: images(raw))
    section(out, "force_mat", lambda: force_mat(raw))
    section(out, "labels", lambda: labels(raw))
    section(out, "release", release)
    section(out, "availability_and_text", availability_and_text)
    return out


def main():
    out = run()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(out, indent=1, default=str))
    errors = [k for k, v in out.items() if isinstance(v, dict) and "error" in v]
    print(f"wp10 audit: {OUTPUT} sections with errors: {errors}")


if __name__ == "__main__":
    main()
