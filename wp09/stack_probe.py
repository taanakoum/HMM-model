"""RCA IT-025 stacking discriminator (H-014): does a fixed blend of the neural forecast with a tool-balanced ridge
fitted on the fit tools only beat both on the inner validation tools?

For every inner fit of each reference extract (notes/data/it025_*_inner.json: fit/query scopes and natural-view point
forecasts of saved fits, no labels), the ridge control's usage_abs design (wp09.trend_probe.features "R") is fitted on
the fit tools with the registered tool weighting and Scaler, for penalties 0.1 (the registered control) and 1.0. Each
query tool's forecast is then w * model + (1 - w) * ridge for the fixed grid w in WEIGHTS; w = 0.5 is the pre-declared
decision value (no weight is tuned on validation tools). Equal-tool MAE in seconds, inner tools only, labels read
inside the job through the registered label reader.

  python -B -m wp09.stack_probe    writes artifacts/wp09/score/stack_probe.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .trend_probe import equal_tool, features, ridge_fit

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = sorted((ROOT / "notes/data").glob("it025_*_inner.json"))
OUTPUT = ROOT / "artifacts/wp09/score/stack_probe.json"
PENALTIES = (0.1, 1.0)
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)  # weight of the neural forecast; 0.5 is the decision value
DECISION_WEIGHT = 0.5


def blend(model, ridge, w):
    return w * np.asarray(model, float) + (1 - w) * np.asarray(ridge, float)


def probe(ref, y, series):
    """Equal-tool MAE per (point readout, penalty, weight) for one reference extract."""
    tools = sorted({u for f in ref["fits"] for u in f["fit_scope"] + f["query_scope"]})
    feats = {u: features(series[u])["R"] for u in tools}
    rows = {u: [i for i, e in enumerate(series[u].ids) if str(e) in y] for u in tools}
    target = {u: np.array([y[str(series[u].ids[i])] for i in rows[u]]) / 100 for u in tools}
    per = defaultdict(lambda: defaultdict(list))  # key -> tool -> occurrence MAE
    for f in ref["fits"]:
        for pen in PENALTIES:
            pred = ridge_fit([tuple(a[rows[u]] for a in feats[u]) for u in f["fit_scope"]],
                             [target[u] for u in f["fit_scope"]], penalty=pen)
            for u, q in f["predictions"].items():
                ids = [str(series[u].ids[i]) for i in rows[u]]
                r = dict(zip(ids, np.maximum(0, pred(*(a[rows[u]] for a in feats[u]))) * 100))
                for field in ("mean", "median"):
                    m = dict(zip(q["events"], q[field]))
                    ev = [e for e in ids if e in m]
                    truth = np.array([y[e] for e in ev])
                    for w in WEIGHTS:
                        p = blend([m[e] for e in ev], [r[e] for e in ev], w)
                        per[f"{field}|p{pen}|w{w}"][u].append(float(np.mean(np.abs(p - truth))))
    return {k: dict(mae_s=equal_tool(v), per_tool_s={u: float(np.mean(x)) for u, x in sorted(v.items())})
            for k, v in per.items()}


def run(references=REFERENCES):
    from .score import labels_for  # registered label reader (inner tools only are requested)
    out = {}
    for path in references:
        ref = json.loads(Path(path).read_text())
        tools = sorted({u for f in ref["fits"] for u in f["fit_scope"] + f["query_scope"]})
        y, _, series = labels_for(ref["dataset"], tools)
        out[f"{ref['run']}|{ref['arch']}"] = probe(ref, y, series)
    summary = {name: {k: round(v["mae_s"], 1) for k, v in res.items() if k.endswith(("w0.0", "w0.5", "w1.0"))}
               for name, res in out.items()}
    return dict(results=out, summary=summary, decision_weight=DECISION_WEIGHT,
                note="inner splits only; ridge = registered control design (usage_abs) fitted on the fit tools; "
                     "w = weight of the neural forecast (w1.0 = model alone, w0.0 = ridge alone)")


def main_from_diagnose():
    out = run()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(out, indent=1))
    print("stack_probe:", json.dumps(out["summary"]))


if __name__ == "__main__":
    main_from_diagnose()
