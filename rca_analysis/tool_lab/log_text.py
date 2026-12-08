"""Does the maintenance-log TEXT carry the new information through the pinned Qwen encoder? (IT-006 verification)

Real Nonastreda, fold-0 inner rotations, extended inputs, wear-threshold labels. Reports are built with the pipeline's
own wp09.maintenance_log.tool_logs (force sentence from wp06.multimodal_features.report_text), embedded with the pinned
Qwen3-Embedding (wp09.paths.hub_snapshot, wp04.encoders.text_tokens: last-token pooling, 256-token cap) exactly as
extraction does. Probes (tool-balanced ridge, wp02 tuning rule): P (usage + force bank) vs P + old force-only report
embeddings vs P + maintenance-log embeddings (raw 1024-d, no cross-tool PCA). Targets: wear (um) and RUL (s).

    python -m rca_analysis.tool_lab.log_text
"""

import json

import numpy as np

from . import common, extended, harness as H, wear as WR


def main():
    import wp04.encoders as enc
    from wp02.data import Release
    from wp06.multimodal_features import report_text

    from wp09 import maintenance_log as ML, paths

    rel_data = common.load("nonastreda")
    data = extended.build(rel_data, log=lambda s: None)
    fold = common.folds("nonastreda")
    obs = WR.observations("nonastreda", data)
    events = {u: [e for e in Release().read("nonastreda/non-gap-v1/inputs.json") if e["tool"] == u] for u in data}
    raw = common.raw_root() / "raw/nonastreda"
    old, new, words = {}, {}, {}
    for u, d in data.items():
        force = {str(e): report_text(a[:, 1]) for e, a, f in zip(d.ids, d.absolute, d.force)
                 if f and np.isfinite(a[:, 1]).any()}
        old[u] = force
        photos = ML.tool_photos("nonastreda", events[u], raw)
        new[u] = ML.tool_logs(events[u], force, photos, style="numbers")
        words[u] = ML.tool_logs(events[u], force, photos, style="words")
    print("example (numbers):", list(next(iter(new.values())).values())[12])
    print("example (words):  ", list(next(iter(words.values())).values())[12])
    enc.snapshot = paths.hub_snapshot  # the pinned, checksum-verified Qwen (as wp09.paths.use_all_tool_caches does)
    model, tok = enc.load_encoder("text")
    cache = {}

    def embed(texts):
        todo = [t for t in sorted(set(texts)) if t not in cache]
        for i in range(0, len(todo), 8):
            x, lengths = enc.text_tokens(model, tok, todo[i:i + 8])
            assert int(lengths.max()) <= 256, "log over the 256-token budget"
            for t, v in zip(todo[i:i + 8], x[:, 0].numpy()):
                cache[t] = v
    feats = {}
    for name, reports in (("old", old), ("new", new), ("words", words)):
        embed([t for r in reports.values() for t in r.values()])
        feats[name] = {u: np.array([cache[reports[u][str(e)]] if str(e) in reports[u] else np.full(1024, np.nan)
                                    for e in d.ids]) for u, d in data.items()}
    lab = WR.exact_only(WR.residual_labels(data, WR.endpoints(data, obs, 110.0)))
    out = {}
    for target, labels in (("wear", obs), ("rul", lab)):
        a = H.Audit()
        base = H.run_arm("nonastreda", data, labels, fold, "P", a)
        res = {"P": H.equal_tool(base)}
        for name in ("old", "new", "words"):
            H.IMAGE_FEATURES.clear()
            H.IMAGE_FEATURES.update(feats[name])
            rows = H.run_arm("nonastreda", data, labels, fold, "PI", a)
            d = H.paired_delta(rows, base)
            res[f"P+{name}_text"] = dict(mae=H.equal_tool(rows), delta_vs_P=d)
        out[target] = res
        print(target, json.dumps(res, default=lambda v: round(v, 2)))
    (common.LAB / "results" / "log_text.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
