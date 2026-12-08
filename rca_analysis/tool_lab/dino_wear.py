"""Addendum 10.1 (LABEL_REGISTRATION.md): DINOv2 photo features as the wear sensor, Nonastreda.

    python -m rca_analysis.tool_lab.dino_wear

Encoder and preprocessing are the pipeline's own: wp09.paths.hub_snapshot("image") (checksum-verified pinned
revision), wp04.encoders.image_transform (no ROI: centre crop), wp04.encoders.spatial_pool (CLS + 8 pools).
Every photo's SHA-256 must equal the release's native image_hash.
"""

import json

import numpy as np

from wp01.acquire import sha

from . import common, degradation as A, extended, framing as F, harness as H, wear as WR

GRID, PRIMARY = WR.GRID["nonastreda"], WR.PRIMARY["nonastreda"]


def load_dino():
    import torch
    from transformers import AutoModel

    from wp09.paths import hub_snapshot
    path = hub_snapshot("image")
    model, info = AutoModel.from_pretrained(str(path), local_files_only=True, output_loading_info=True,
                                            dtype=torch.float32, attn_implementation="eager")
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs", "unexpected_keys")):
        raise ValueError(f"Incompatible image weights: {info}")
    return model.eval()


def dino_features(data, log=print):
    """{tool: (n_events, 9, 384)} pooled DINOv2 tokens of each pass's tool photo (NaN if no photo)."""
    import torch
    from PIL import Image

    from wp02.data import Release
    from wp04.encoders import image_transform, spatial_pool

    cache = common.CACHE / common._code_hash() / "nonastreda_dino9.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as f:
            if all(u in f.files and len(f[u]) == len(data[u].ids) for u in data):
                return {u: f[u] for u in data}
    native = {r["rid"]: r for r in Release().read("nonastreda/native-source-index.json")}
    folder = common.raw_root() / "raw/nonastreda"
    model = load_dino()
    torch.set_num_threads(4)
    out = {}
    for u, d in data.items():
        feats = np.full((len(d.ids), 9, 384), np.nan, np.float32)
        batch, where = [], []
        for i, e in enumerate(d.ids):
            rid = str(e).removesuffix("/end")
            p = folder / native[rid]["image"]
            if sha(p) != native[rid]["image_hash"]:
                raise AssertionError(f"photo hash mismatch {p}")
            with Image.open(p) as im:
                batch.append(image_transform(im, None)[0])
            where.append(i)
        with torch.inference_mode():
            for s in range(0, len(batch), 16):
                hid = model(pixel_values=torch.stack(batch[s:s + 16])).last_hidden_state
                feats[where[s:s + 16]] = spatial_pool(hid).numpy()
        out[u] = feats
        log(f"dino {u}: {len(where)} photos")
    np.savez_compressed(cache, **out)
    return out


def run_estimators(data, fold, obs, ends, res, estimators):
    rows = {W: {a: [] for a in ["KM-elapsed", "A-meas", *estimators]} for W in GRID}
    wear_err = {a: [] for a in estimators}
    for r, rot in enumerate(fold["inner"]):
        train, val = rot["train"], rot["validation"]
        span = [float(data[u].tau[-1]) for u in train]
        fits = {}
        for a, (feats, arm) in estimators.items():
            H.IMAGE_FEATURES.clear()
            H.IMAGE_FEATURES.update(feats)
            f = A.fit("nonastreda", r, data, obs, train, span, arm=arm)
            est = {u: f.estimate(data[u]) for u in val}  # estimates while this feature set is active
            fits[a] = (f, est)
            for u in val:
                idx, y = H.labelled(data[u], obs[u])
                e = est[u][idx]
                k = np.isfinite(e)
                wear_err[a].append((u, y[k], e[k]))
        f0 = next(iter(fits.values()))[0]
        meas = {u: A.predict_tool(f0, data[u], obs[u], GRID, "meas", seed=r) for u in val}
        preds = {}
        for a, (f, est) in fits.items():
            preds[a] = {}
            for u in val:  # feed the stored estimates through the same first-passage machinery
                fake = {ev: float(w) for ev, w in zip(data[u].ids, est[u]) if np.isfinite(w)}
                g = A.Fitted(**{**f.__dict__, "s_meas": f.s_est})
                preds[a][u] = A.predict_tool(g, data[u], fake, GRID, "meas", seed=r)
        for W in GRID:
            e = {u: ends[W][u] for u in train}
            km = WR.km_median([x.time for x in e.values()], [x.event for x in e.values()])
            for u in val:
                d = data[u]
                rows[W]["KM-elapsed"].append(F.row(r, u, d, res[W][u], np.maximum(km - d.tau, 0)))
                q = np.array([p[W] for p in meas[u]])
                rows[W]["A-meas"].append(F.row(r, u, d, res[W][u], q[:, 0], q[:, 1], q[:, 2]))
                for a in estimators:
                    q = np.array([p[W] for p in preds[a][u]])
                    rows[W][a].append(F.row(r, u, d, res[W][u], q[:, 0], q[:, 1], q[:, 2]))
    return rows, wear_err


def main():
    rel = common.load("nonastreda")
    data = extended.build(rel, log=lambda s: None)
    fold = common.folds("nonastreda")
    obs = WR.observations("nonastreda", data)
    dino = dino_features(data)
    d9 = {u: v.reshape(len(v), -1).astype(float) for u, v in dino.items()}
    d1 = {u: v[:, 0, :].astype(float) for u, v in dino.items()}
    ends = {W: WR.endpoints(data, obs, W) for W in GRID}
    res = {W: WR.residual_labels(data, ends[W]) for W in GRID}
    rows, wear_err = run_estimators(data, fold, obs, ends, res, {"A-dino": (d9, "I"), "A-dino-cls": (d1, "I")})
    out = dict(wear={}, thresholds={})
    for a, items in wear_err.items():
        y = np.concatenate([i[1] for i in items])
        e = np.concatenate([i[2] for i in items])
        bias = [float(np.mean(i[2] - i[1])) for i in items]
        out["wear"][a] = dict(mae=float(np.mean([np.mean(np.abs(i[2] - i[1])) for i in items])),
                              r2=float(1 - np.mean((e - y) ** 2) / np.var(y)), mean_abs_tool_bias=float(np.mean(np.abs(bias))),
                              within_sd=float(np.mean([np.std(i[2] - i[1]) for i in items])), biases=bias)
    for W in GRID:
        S = {a: F.summarise(v) for a, v in rows[W].items()}
        for a, s in S.items():
            s["vs_km"] = F.paired(s["per_tool"], S["KM-elapsed"]["per_tool"]) if a != "KM-elapsed" else None
        out["thresholds"][W] = S
    s = out["thresholds"][PRIMARY]["A-dino"]
    out["rule_met"] = bool(s["vs_km"]["hi"] < 0 and (s["c_index"] or 0) > .5)
    R = common.LAB / "results"
    (R / "dino_wear.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    L = ["# Addendum 10.1: DINOv2 photo features as the wear sensor (Nonastreda)", "",
         "| estimator | wear MAE (um) | R² | mean abs per-tool bias (um) | within-tool SD (um) |", "|---|---:|---:|---:|---:|"]
    L += [f"| {a} | {v['mae']:.1f} | {v['r2']:.2f} | {v['mean_abs_tool_bias']:.1f} | {v['within_sd']:.1f} |"
          for a, v in out["wear"].items()]
    for W, S in out["thresholds"].items():
        L += ["", f"### W = {W:.0f} um" + (" (primary)" if W == PRIMARY else ""), "",
              "| arm | MAE (s) | early / mid / late | vs KM [95 %] | C | cov80 |", "|---|---:|---|---|---:|---:|"]
        for a, s in S.items():
            v = s["vs_km"]
            L.append(f"| {a} | {s['equal_tool_mae']:,.0f} | {' / '.join(F.f0(x) for x in s['thirds'])} | "
                     + (f"{v['delta']:+,.0f} [{v['lo']:+,.0f}, {v['hi']:+,.0f}]" if v else "ref") + " | "
                     + (f"{s['c_index']:.2f}" if s["c_index"] is not None else "-") + " | "
                     + (f"{s['coverage80']:.0%}" if s["coverage80"] is not None else "-") + " |")
    L += ["", f"**Registered rule (A-dino beats KM at 110 um, interval excludes 0, C > 0.5): "
              f"{'met' if out['rule_met'] else 'not met'}.**"]
    (R / "DINO_WEAR_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
