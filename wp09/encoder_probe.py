"""RCA encoder probe (Q-006, user decision 2026-12-06): do the frozen Mantis-8M force embeddings carry RUL / life-stage
information on unseen tools beyond the 60 hand-made descriptors? Diagnostic only; the encoders stay frozen.

On the inner splits of the reference extract (notes/data/it005_reference_inner.json: fit tools -> validation tools,
inner tools only, outer-test tools never enter), a tool-balanced ridge (wp09.trend_probe.ridge_fit, Scaler fitted on the
fit tools) is trained on the fit tools and scored on the validation tools with these inputs:
  R    the registered ridge control design usage_abs (context, tau/100, 24 per-axis + 12 cross-axis descriptors)
  D    the 36 descriptors alone (no clock, no context)
  M    Mantis: per axis mean of the valid tokens (3 x 256), reduced by PCA fitted on the fit tools' rows (k components)
  RM   R + M
Targets: RUL (equal-tool MAE in s) and life fraction tau / (tau + RUL) (equal-tool MAE). A penalty sweep guards
against a penalty artefact. Events without a Mantis row have missing M (the Scaler's known flags carry it).

  python -B -m wp09.encoder_probe        writes artifacts/wp09/score/encoder_probe.json (also called by wp09.diagnose)
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from wp02.probes import design
from . import paths
from .trend_probe import REFERENCE, equal_tool, ridge_fit

OUTPUT = Path(__file__).resolve().parents[1] / "artifacts/wp09/score/encoder_probe.json"
PENALTIES = (0.1, 1.0, 10.0, 100.0)
COMPONENTS = (8, 32)


def mantis_rows(ds, u, ids):
    """[n, 768] per-axis mean of valid Mantis tokens for each series event id (NaN where the event has none)."""
    out = np.full((len(ids), 768), np.nan)
    f = paths.MANTIS / "features" / f"{ds}-{u}.npz"
    with np.load(f, allow_pickle=False) as z:
        index = {str(e): i for i, e in enumerate(z["ids"])}
        tokens, masks = z["tokens"].astype(np.float64), z["masks"]
    for r, e in enumerate(ids):
        i = index.get(str(e))
        if i is None:
            continue
        pooled = []
        for a in range(3):
            m = masks[i, a]
            pooled.append(tokens[i, a][m].mean(0) if m.any() else np.full(256, np.nan))
        out[r] = np.concatenate(pooled)
    return out


def pca(blocks, k):
    """Principal axes of the finite rows of the given (fit-tool) blocks, each tool weighted equally."""
    rows = [b[np.isfinite(b).all(1)] for b in blocks]
    rows = [r for r in rows if len(r)]
    mean = np.mean([r.mean(0) for r in rows], axis=0)
    x = np.vstack([(r - mean) / np.sqrt(len(r)) for r in rows])
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    basis = vt[:k].T

    def project(b):
        return np.where(np.isfinite(b).all(1, keepdims=True), np.nan_to_num(b - mean) @ basis, np.nan)
    return project


def run(reference=REFERENCE):
    ref = json.loads(Path(reference).read_text())
    ds = ref["dataset"]
    from .score import labels_for  # registered label reader (inner tools only are requested)
    tools = sorted({u for f in ref["fits"] for u in f["fit_scope"] + f["query_scope"]})
    y, _, series = labels_for(ds, tools)
    rows = {u: [i for i, e in enumerate(series[u].ids) if str(e) in y] for u in tools}
    rul = {u: np.array([y[str(series[u].ids[i])] for i in rows[u]]) / 100 for u in tools}
    tau = {u: series[u].tau[rows[u]] / 100 for u in tools}
    frac = {u: tau[u] / (tau[u] + rul[u]) for u in tools}
    base = {}
    for u in tools:
        x, flags = design(series[u], "usage_abs", np.full((3, 8), np.nan))
        base[u] = (x[rows[u]], flags[rows[u]])
    mant = {u: mantis_rows(ds, u, [series[u].ids[i] for i in rows[u]]) for u in tools}
    coverage = float(np.mean([np.isfinite(mant[u]).all(1).mean() for u in tools]))

    def inputs(u, kind, project):
        x, flags = base[u]
        empty = np.empty((len(x), 0))
        if kind == "R":
            return x, flags
        if kind == "D":
            return x[:, 4:], empty  # usage_abs values: 3 context, tau/100, then the 36 descriptors
        m = project(mant[u])
        if kind == "M":
            return m, empty
        return np.hstack((x, m)), flags  # RM

    results = {}
    for target_name, target in (("rul", rul), ("life_fraction", frac)):
        scale = 100.0 if target_name == "rul" else 1.0
        res = {}
        for k in COMPONENTS:
            for pen in PENALTIES:
                for kind in ("R", "D", "M", "RM"):
                    if kind in ("R", "D") and k != COMPONENTS[0]:
                        continue
                    per = defaultdict(list)
                    for f in ref["fits"]:
                        project = pca([mant[u] for u in f["fit_scope"]], k)
                        fit = [inputs(u, kind, project) for u in f["fit_scope"]]
                        pred = ridge_fit(fit, [target[u] for u in f["fit_scope"]], pen)
                        for u in f["query_scope"]:
                            p = pred(*inputs(u, kind, project))
                            p = np.clip(p, 0, None) if target_name == "rul" else np.clip(p, 0, 1)
                            per[u].append(float(np.mean(np.abs(p - target[u])) * scale))
                    name = kind if kind in ("R", "D") else f"{kind}_pca{k}"
                    res.setdefault(name, {})[str(pen)] = equal_tool(per)
        results[target_name] = res
    best = {t: {n: min(v.values()) for n, v in r.items()} for t, r in results.items()}
    return dict(reference_run=ref["run"], dataset=ds, n_fits=len(ref["fits"]), mantis_row_coverage=coverage,
                by_penalty=results, best_over_penalty=best,
                note="inner splits only; ridge as the registered control; PCA and scaling fitted on fit tools only")


def main_from_diagnose(reference=REFERENCE):
    out = run(reference)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(out, indent=1))
    print("encoder_probe:", json.dumps(out["best_over_penalty"]))


if __name__ == "__main__":
    paths.use_all_tool_caches()
    main_from_diagnose()
