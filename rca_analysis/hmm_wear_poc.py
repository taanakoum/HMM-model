"""Proof of concept (labels only, no training): would anchoring CT-HMM stages to relative wear help RUL?

A stage anchored to wear progress p(t) implies a life estimate L = tau / p and RUL = L - tau. Two progress signals, each converted to RUL by L = tau / p (ratio) or RUL = (1 - p) * fleet life (linear):
  relative  p = (w - w0) / (w_end - w0)   (the proposed anchor; w_end = the tool's own final wear: known only at failure)
  absolute  p = (w - w0) / (W_end - w0)   (W_end = mean final wear of the OTHER tools: what features could reveal)
w0 = the tool's first reading (causal). Both are ORACLES in the sense that measured wear is used directly (the model only
sees force/image/text). Compared with the elapsed-life control (LOTO fleet life - tau) and A1rw (outer refit, natural
view) on the same events, equal-tool MAE and per-tool bias. Also: agreement of relative wear with life fraction.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a1rw_data as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/a1rw/hmm_wear_poc.json"


def main():
    spec = json.loads((ROOT / "configs/wp09.json").read_text())["wear_auxiliary"]["readings"]["nonastreda"]
    traj = json.loads((ROOT / spec["file"]).read_bytes())["trajectories"]
    outer = D.load("A1rw", "outer")
    tools = {}
    for k, us in outer.items():
        for u, views in us.items():
            a = views[D.NATURAL]
            tools[u] = dict(k=k, events=list(a["events"]) if "events" in a else None, tau=a["tau_s"], y=a["y"],
                            pred=a["mean"])
    life = {u: float(np.median(t["tau"] + t["y"])) for u, t in tools.items()}
    w_end = {u: float([r["wear_um"] for r in traj[u] if r.get("wear_um") is not None][-1]) for u in traj}
    res, rows = {}, []
    for u, t in sorted(tools.items(), key=lambda kv: int(kv[0][1:])):
        wr = {r["event_id"]: r for r in traj[u] if r.get("wear_um") is not None}
        r = json.loads(D.fit_path(t["k"], "A1rw", "refit").read_text())["predictions"][u][D.NATURAL]
        ev = list(r["events"])
        order = np.argsort(np.asarray(r["tau_s"], float), kind="stable")
        ev = [ev[i] for i in order]
        ys = np.asarray(r["y"], float)[order]
        keep = [i for i, e in enumerate(ev) if e in wr and np.isfinite(ys[i])]
        tau = np.array([wr[ev[i]]["tau_s"] for i in keep])
        y = ys[keep]
        pred = np.asarray(r["mean"], float)[order][keep]
        w = np.array([wr[ev[i]]["wear_um"] for i in keep])
        w0 = w[0]
        others = [u2 for u2 in tools if u2 != u]
        fleet_life = float(np.mean([life[o] for o in others]))
        fleet_wend = float(np.mean([w_end[o] for o in others]))
        cap = 3 * fleet_life

        def from_progress(p):
            p = np.clip(p, 1e-3, None)
            lf = np.minimum(tau / p, cap)
            return np.maximum(0.0, lf - tau)

        rel = np.clip((w - w0) / max(w_end[u] - w0, 1e-6), 0, 1.5)
        ab = np.clip((w - w0) / max(fleet_wend - w0, 1e-6), 0, 1.5)
        frac = tau / life[u]
        f = dict(elapsed=np.maximum(0.0, fleet_life - tau), A1rw=pred,
                 rel_ratio=from_progress(rel), abs_ratio=from_progress(ab),
                 rel_linear=(1 - np.clip(rel, 0, 1)) * fleet_life, abs_linear=(1 - np.clip(ab, 0, 1)) * fleet_life)
        last = y <= np.percentile(y, 33.3)
        lastthird = {m: float(np.mean(np.abs(v - y)[last])) for m, v in f.items()}
        res[u] = dict(fold=t["k"], events=len(keep), life_s=life[u], final_wear_um=w_end[u],
                      fleet_final_wear_um=fleet_wend,
                      relwear_vs_lifefrac_corr=float(np.corrcoef(rel, frac)[0, 1]),
                      relwear_minus_lifefrac_mean_abs=float(np.mean(np.abs(rel - frac))),
                      mae_s={m: float(np.mean(np.abs(v - y))) for m, v in f.items()},
                      bias_s={m: float(np.mean(v - y)) for m, v in f.items()}, last_third_mae_s=lastthird)
    models = ("A1rw", "elapsed", "rel_linear", "abs_linear", "rel_ratio", "abs_ratio")
    summary = {m: dict(equal_tool_mae_s=float(np.mean([res[u]["mae_s"][m] for u in res])),
                       last_third_mae_s=float(np.mean([res[u]["last_third_mae_s"][m] for u in res])),
                       tools_better_than_elapsed=int(sum(res[u]["mae_s"][m] < res[u]["mae_s"]["elapsed"] for u in res)))
               for m in models}
    out = dict(doc=__doc__, per_tool=res, summary=summary,
               relwear_vs_lifefrac_corr_mean=float(np.mean([res[u]["relwear_vs_lifefrac_corr"] for u in res])),
               relwear_minus_lifefrac_mean_abs=float(np.mean([res[u]["relwear_minus_lifefrac_mean_abs"] for u in res])))
    OUT.write_text(json.dumps(out, indent=1))
    print(f"{'tool':5}{'fold':>5}{'wear_end':>9}{'r(relw,frac)':>13}" + "".join(f"{m[:12]:>14}" for m in models))
    for u, v in res.items():
        print(f"{u:5}{v['fold']:>5}{v['final_wear_um']:>9.0f}{v['relwear_vs_lifefrac_corr']:>13.2f}"
              + "".join(f"{v['mae_s'][m]:>7.0f}({v['bias_s'][m]:+5.0f})" for m in models))
    print("equal-tool MAE:", {m: round(s["equal_tool_mae_s"]) for m, s in summary.items()})
    print("equal-tool last-third MAE:", {m: round(s["last_third_mae_s"]) for m, s in summary.items()})
    print("tools better than elapsed:", {m: s["tools_better_than_elapsed"] for m, s in summary.items()})
    print("mean corr(relative wear, life fraction):", round(out["relwear_vs_lifefrac_corr_mean"], 3),
          " mean |relwear - lifefrac|:", round(out["relwear_minus_lifefrac_mean_abs"], 3))


if __name__ == "__main__":
    main()
