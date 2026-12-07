"""Do chip and workpiece photos add information beyond force? (evidence for IT-006, real Nonastreda data)

Chip and workpiece photos (raw/nonastreda/chip, work) are never used by the model and never by the labels (flank wear
is graded on the tool photos). Per pass, simple interpretable statistics:
  chip: brightness, dark-discolouration fraction, saturation, edge density
  work: texture (gradient) energy, grey SD (roughness proxy), brightness
each expressed relative to the tool's own early passes (median of operations <= 4, strictly earlier) and LAGGED one
pass (a log entry at pass end i describes the photos of pass i-1), exactly as the maintenance-log text will.
Tests on the inner rotations of outer fold 0 (extended inputs, wear-threshold labels):
  wear estimation R2 and RUL MAE of the P arm vs P + chip/work statistics.

    python -m rca_analysis.tool_lab.chip_work
"""

import json

import numpy as np

from . import common, extended, harness as H, wear as WR

FEATURES = ("chip_brightness", "chip_dark_fraction", "chip_saturation", "chip_edges",
            "work_texture", "work_grey_sd", "work_brightness")


def photo_stats(chip_path, work_path):
    from PIL import Image

    out = np.full(len(FEATURES), np.nan)
    try:
        with Image.open(chip_path) as im:
            hsv = np.asarray(im.convert("HSV").resize((256, 256)), float) / 255
            g = np.asarray(im.convert("L").resize((256, 256)), float) / 255
        gx, gy = np.abs(np.diff(g, axis=1)), np.abs(np.diff(g, axis=0))
        out[:4] = (hsv[..., 2].mean(), float((hsv[..., 2] < .25).mean()), hsv[..., 1].mean(),
                   float(((gx[:-1] + gy[:, :-1]) > .1).mean()))
    except FileNotFoundError:
        pass
    try:
        with Image.open(work_path) as im:
            g = np.asarray(im.convert("L").resize((256, 256)), float) / 255
        out[4:] = (float((np.abs(np.diff(g, axis=1))[:-1] + np.abs(np.diff(g, axis=0))[:, :-1]).mean()), g.std(), g.mean())
    except FileNotFoundError:
        pass
    return out


def tool_features(d, cache):
    """(n_events, 2 * k): lagged-by-one relative chip/work statistics, NaN where unavailable."""
    raw = common.raw_root() / "raw/nonastreda"
    stats = []
    for e in d.ids:
        rid = str(e).removesuffix("/end")
        if rid not in cache:
            cache[rid] = photo_stats(raw / "chip" / f"{rid}.jpg", raw / "work" / f"{rid}.png")
        stats.append(cache[rid])
    stats = np.asarray(stats)
    lagged = np.vstack([np.full((1, stats.shape[1]), np.nan), stats[:-1]])  # pass i sees pass i-1
    lag_ops = np.r_[0, d.operation[:-1]]
    rel = np.full_like(lagged, np.nan)
    for i in range(len(lagged)):
        early = [j for j in range(i) if lag_ops[j] <= 4 and lag_ops[j] >= 1 and np.isfinite(lagged[j]).any()]
        if early:
            ref = np.nanmedian(lagged[early], axis=0)
            rel[i] = lagged[i] - ref
    return np.hstack((lagged, rel))


def main():
    rel = common.load("nonastreda")
    data = extended.build(rel, log=lambda s: None)
    fold = common.folds("nonastreda")
    obs = WR.observations("nonastreda", data)
    cache = {}
    cw = {u: tool_features(d, cache) for u, d in data.items()}
    H.IMAGE_FEATURES.clear()
    H.IMAGE_FEATURES.update(cw)  # reuse the harness 'img' block for the chip/work statistics
    ends = WR.endpoints(data, obs, 110.0)
    lab = WR.exact_only(WR.residual_labels(data, ends))
    out = {}
    for target, labels in (("wear", obs), ("rul", lab)):
        audit = H.Audit()
        rows = {arm: H.run_arm("nonastreda", data, labels, fold, arm, audit) for arm in ("P", "PI")}
        res = {}
        for arm, rr in rows.items():
            y = np.concatenate([r["true"] for r in rr])
            p = np.concatenate([r["pred"] for r in rr])
            res[arm] = dict(equal_tool_mae=H.equal_tool(rr), r2=float(1 - np.mean((y - p) ** 2) / np.var(y)))
        res["delta_PI_vs_P"] = H.paired_delta(rows["PI"], rows["P"])
        out[target] = res
    print(json.dumps(out, indent=1, default=float))
    (common.LAB / "results" / "chip_work.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
