"""VLT-HMM spec §46.5 diagnostics of the synthetic maintenance logs, on inner splits only (the 20 inner fits of the
WP09 proxy reference, notes/data/it005_reference_inner.json; outer-test tools never enter). Diagnostic only: no model
or selection reads the output.

  text-only skill   tool-balanced ridge from PCA-8 of the latest available K vector (causal as-of join at each pass
                    end) to RUL, vs the elapsed-life control and an exposure-only ridge (equal-tool MAE, inner OOF)
  independence      ridge from K (or exposure) to the current pass's per-axis log RMS; out-of-sample R2 on query tools
  endpoint          ridge score on inspection-entry vectors for "final inspection of the stream"; pooled AUC on query
                    tools, vs the same with exposure only (exposure alone already ranks the latest inspection high)

  python -B -m wp10.text.diagnostics    writes artifacts/wp10/text_diagnostics.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import build, logs

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "notes/data/it005_reference_inner.json"
OUTPUT = ROOT / "artifacts/wp10/text_diagnostics.json"
PENALTY = 1.0
K = 8


def as_of(stream_ids, entries):
    """For each stream position i: the entry with the latest write position <= i (ties: latest event), or None."""
    pos = {e: i for i, e in enumerate(stream_ids)}
    by_write = sorted(entries, key=lambda x: (pos[x["written_at_event_id"]], pos[x["event_id"]]))
    out, j, last = [], 0, None
    for i in range(len(stream_ids)):
        while j < len(by_write) and pos[by_write[j]["written_at_event_id"]] <= i:
            last = by_write[j]
            j += 1
        out.append(last)
    return out


def ridge(blocks, targets, penalty=PENALTY):
    """Tool-balanced ridge, standardization fitted on the given (fit) tools only. Rows with NaN features are excluded
    from fitting; at prediction a NaN row gets the fitted intercept (feature mean)."""
    X = [b[np.isfinite(b).all(1)] for b in blocks]
    Y = [t[np.isfinite(b).all(1)] for b, t in zip(blocks, targets)]
    keep = [i for i, x in enumerate(X) if len(x)]
    X, Y = [X[i] for i in keep], [Y[i] for i in keep]
    w = np.concatenate([np.full(len(x), 1 / (len(X) * len(x))) for x in X])
    A, y = np.vstack(X), np.concatenate(Y)
    mu = w @ A
    sd = np.sqrt(w @ (A - mu) ** 2) + 1e-9
    Z = (A - mu) / sd
    ybar = w @ y
    wy = w[:, None] if y.ndim == 2 else w  # multi-output targets (N, m) need per-row weights broadcast over m
    coef = np.linalg.solve(Z.T @ (w[:, None] * Z) + penalty * np.eye(Z.shape[1]), Z.T @ (wy * (y - ybar)))

    def predict(b):
        z = np.nan_to_num((b - mu) / sd)
        return ybar + z @ coef
    return predict


def auc(scores, labels):
    s, lab = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = s[lab], s[~lab]
    if not len(pos) or not len(neg):
        return None
    return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


def r2(y, p):
    sst = float(np.sum((y - y.mean(0)) ** 2))
    return 1 - float(np.sum((y - p) ** 2)) / sst if sst > 0 else None


def load_vectors(folder, variant):
    with np.load(folder / f"embeddings-{variant}.npz", allow_pickle=False) as z:
        return {str(t): v for t, v in zip(z["text"], z["vectors"])}


def tool_data(u, stream, entries_by_variant, vectors, y, series):
    ids = [e["event_id"] for e in stream]
    pos = {e: i for i, e in enumerate(ids)}
    s = series[u]
    rows = [i for i, e in enumerate(s.ids) if str(e) in y]
    data = dict(tau=np.array([s.tau[i] for i in rows])[:, None] / 100,
                y=np.array([y[str(s.ids[i])] for i in rows]) / 100,
                rms=np.array([s.absolute[i][:, 1] for i in rows]))
    for v, entries in entries_by_variant.items():
        latest = as_of(ids, entries)
        vec = []
        for i in rows:
            ent = latest[pos[str(s.ids[i])]]
            t = logs.text(ent) if ent else ""
            vec.append(vectors[v].get(t, np.full(1024, np.nan)) if t else np.full(1024, np.nan))
        data[v] = np.array(vec)
        insp = [x for x in entries if stream[pos[x["event_id"]]]["kind"] == "inspection"]
        last_insp = max((i for i, e in enumerate(stream) if e["kind"] == "inspection"), default=-1)
        data[v + "_insp"] = np.array([vectors[v].get(logs.text(x), np.full(1024, np.nan)) for x in insp])
        data["insp_tau"] = np.array([stream[pos[x["event_id"]]]["tau_s"] for x in insp])[:, None] / 100
        data["insp_final"] = np.array([pos[x["event_id"]] == last_insp for x in insp])
    return data


def run(reference=REFERENCE, folder=None):
    from wp09.score import labels_for  # registered label reader; only inner tools are requested
    folder = folder or build.OUT / build.DS
    ref = json.loads(Path(reference).read_text())
    tools = sorted({u for f in ref["fits"] for u in f["fit_scope"] + f["query_scope"]})
    y, tails, series = labels_for(build.DS, tools)
    streams = build.read_inputs()
    variants = ("full", "noforce")
    vectors = {v: load_vectors(folder, v) for v in variants}
    entries = {u: {v: [json.loads(x) for x in (folder / v / f"{u}.jsonl").read_text().splitlines()] for v in variants}
               for u in tools}
    D = {u: tool_data(u, streams[u], entries[u], vectors, y, series) for u in tools}

    mae = defaultdict(lambda: defaultdict(list))
    indep = defaultdict(list)
    end_auc = defaultdict(list)
    for f in ref["fits"]:
        fit, query = f["fit_scope"], f["query_scope"]
        life = float(np.mean([tails[u]["endpoint_s"] for u in fit])) / 100
        feats = {}
        for v in variants:
            proj = pca_fit([D[u][v] for u in fit], K)
            feats["K-" + v] = {u: proj(D[u][v]) for u in tools}
            projI = pca_fit([D[u][v + "_insp"] for u in fit], K)
            featsI = {u: projI(D[u][v + "_insp"]) for u in fit + query}
            clf = ridge([featsI[u] for u in fit], [D[u]["insp_final"].astype(float) for u in fit])
            end_auc["K-" + v].append(auc(np.concatenate([clf(featsI[u]) for u in query]),
                                         np.concatenate([D[u]["insp_final"] for u in query])))
        clf = ridge([D[u]["insp_tau"] for u in fit], [D[u]["insp_final"].astype(float) for u in fit])
        end_auc["exposure"].append(auc(np.concatenate([clf(D[u]["insp_tau"]) for u in query]),
                                       np.concatenate([D[u]["insp_final"] for u in query])))
        feats["exposure"] = {u: D[u]["tau"] for u in tools}
        for name, fx in feats.items():
            pred = ridge([fx[u] for u in fit], [D[u]["y"] for u in fit])
            for u in query:
                mae[name][u].append(float(np.mean(np.abs(np.maximum(0, pred(fx[u])) - D[u]["y"])) * 100))
            ok = {u: np.isfinite(D[u]["rms"]).all(1) for u in tools}
            reg = ridge([fx[u][ok[u]] for u in fit], [D[u]["rms"][ok[u]] for u in fit])
            yq = np.vstack([D[u]["rms"][ok[u]] for u in query])
            pq = np.vstack([reg(fx[u][ok[u]]) for u in query])
            indep[name].append(r2(yq, pq))
        for u in query:
            mae["elapsed_life"][u].append(float(np.mean(np.abs(np.maximum(0, life - D[u]["tau"][:, 0]) - D[u]["y"]))
                                                * 100))
            cst = float(np.mean([D[t]["y"].mean() for t in fit]))
            mae["constant (K-null)"][u].append(float(np.mean(np.abs(cst - D[u]["y"])) * 100))
    eq = {k: float(np.mean([np.mean(x) for x in v.values()])) for k, v in mae.items()}
    mean = lambda xs: float(np.mean([x for x in xs if x is not None])) if any(x is not None for x in xs) else None  # noqa: E731
    return dict(
        note="inner splits only (20 inner fits of the WP09 proxy reference); synthetic maintenance logs (simulated)",
        generator=logs.VERSION, n_fits=len(ref["fits"]), pca_components=K, penalty=PENALTY,
        text_only_equal_tool_mae_s=eq,
        text_only_per_tool_mae_s={k: {u: float(np.mean(x)) for u, x in v.items()} for k, v in mae.items()},
        independence_r2_current_log_rms={k: mean(v) for k, v in indep.items()},
        endpoint_final_inspection_auc={k: mean(v) for k, v in end_auc.items()},
    )


def pca_fit(blocks, k):
    from wp09.encoder_probe import pca
    return pca(blocks, k)


def main():
    out = run()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(out, indent=1))
    print("wp10 text diagnostics:", json.dumps({k: out[k] for k in ("text_only_equal_tool_mae_s",
          "independence_r2_current_log_rms", "endpoint_final_inspection_auc")}))


if __name__ == "__main__":
    main()
