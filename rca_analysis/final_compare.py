"""Final comparison: candidate arms (IT-003: A1rwC, A1rwCL) vs the baseline A1rw, raw and with the M3 RUL-clock filter.

Every per-arm metric comes from the same code (a1rw_posthoc.py + a1rw_report.py run per arm into docs/final/<arm>/);
this script only aligns them on identical events and adds paired tool-level tests and the selection.
Selection rule (fixed before any outer number is read): the candidate whose '+M3' version has the lowest equal-tool
INNER out-of-fold MAE; it replaces A1rw+M3 only if that inner MAE is lower than A1rw+M3's (575 s).
Usage: FINAL_ARMS=A1rwC,A1rwCL P14_FIT_SOURCES='{...}' python3 rca_analysis/final_compare.py [inner|all]
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a1rw_data as D  # noqa: E402
from a1rw_report import STAGES, cluster_boot, point_metrics, stage_mask  # noqa: E402
from svgplot import bar_chart  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / os.environ.get("FINAL_BASE", "docs/a1rw")  # v8 (IT-005): the same-folds A1rw report directory
FINAL = ROOT / os.environ.get("FINAL_DIR", "docs/final")
M3 = "M3 constant-gain RUL-clock filter"
ARMS = [a for a in os.environ.get("FINAL_ARMS", "A1rwC,A1rwCL").split(",") if a]
KEYS = ("mae_s", "mape_pct", "nmae_pct", "mdape_pct", "wape_pct", "bias_s", "within20pct_y_pct")


def forecasts(d):
    return json.loads((d / "posthoc_forecasts.json").read_text())


def units(part):
    base = D.load("A1rw", part)
    fb = forecasts(BASE)
    fc = {a: forecasts(FINAL / D.arm_dir(a)) for a in ARMS if (FINAL / D.arm_dir(a) / "posthoc_forecasts.json").exists()}
    out = []
    for k in D.FOLDS:
        for u, views in base[k].items():
            a = views[D.NATURAL]
            T = float(np.median(a["y"] + a["tau_s"]))
            key = f"{k}|{u}"
            pred = {"A1rw": np.asarray(fb["M0 raw"][part][key]["x"]), "A1rw+M3": np.asarray(fb[M3][part][key]["x"]),
                    "Elapsed": a["elapsed"]}
            for arm, f in fc.items():
                if key in f["M0 raw"][part]:
                    pred[arm] = np.asarray(f["M0 raw"][part][key]["x"])
                    pred[arm + "+M3"] = np.asarray(f[M3][part][key]["x"])
            for name, x in pred.items():
                if len(x) != len(a["y"]):
                    raise ValueError(f"{name} {key}: {len(x)} forecasts vs {len(a['y'])} events (not aligned)")
            out.append(dict(fold=k, tool=u, y=a["y"], tau=a["tau_s"], T=T, frac=a["tau_s"] / T, pred=pred,
                            elapsed=a["elapsed"]))
    return out


def models_of(us):
    names = set.intersection(*(set(un["pred"]) for un in us))
    order = ["A1rw", "A1rw+M3"] + [n for a in ARMS for n in (a, a + "+M3")] + ["Elapsed"]
    return [n for n in order if n in names]


def per_tool(us, model, st):
    """{tool: metric dict} averaged over a tool's units (inner: its 4 fold appearances)."""
    acc = {}
    for un in us:
        m = stage_mask(un, st)
        if m.sum() == 0:
            continue
        pm = point_metrics(un["y"][m], un["pred"][model][m], un["T"], un["elapsed"][m])
        acc.setdefault(un["tool"], []).append(pm)
    return {t: {k: float(np.nanmean([p[k] for p in ps if p.get(k) is not None])) for k in KEYS + ("elapsed_mae_s",)}
            for t, ps in acc.items()}


def table(us):
    res = {}
    for st in STAGES:
        res[st] = {}
        for model in models_of(us):
            pt = per_tool(us, model, st)
            agg = {k: float(np.mean([v[k] for v in pt.values()])) for k in KEYS}
            el = float(np.mean([v["elapsed_mae_s"] for v in pt.values()]))
            agg["skill_vs_elapsed"] = 1 - agg["mae_s"] / el
            agg["tools"] = len(pt)
            res[st][model] = agg
    return res


def paired(us, a, b):
    out = {}
    for st in ("overall", "first third", "middle third", "last third", "last 600 s"):
        pa, pb = per_tool(us, a, st), per_tool(us, b, st)
        tools = sorted(set(pa) & set(pb))
        out[st] = cluster_boot({t: pa[t]["mae_s"] - pb[t]["mae_s"] for t in tools})
    return out


def select(inner):
    cands = [(inner["overall"][a + "+M3"]["mae_s"], a) for a in ARMS if a + "+M3" in inner["overall"]]
    if not cands:
        return None, "no candidate results"
    best_mae, best = min(cands)
    ref = inner["overall"]["A1rw+M3"]["mae_s"]
    if best_mae < ref:
        return best, f"{best}+M3 inner MAE {best_mae:.0f} s < A1rw+M3 {ref:.0f} s"
    return None, f"best candidate {best}+M3 inner MAE {best_mae:.0f} s >= A1rw+M3 {ref:.0f} s: A1rw+M3 kept"


def side_metrics(arm_dir, arm):
    m = json.loads((arm_dir / "metrics.json").read_text())
    am3 = arm + "+M3"
    mond = f"{am3} Mondrian conformal, floored (inner-fitted)"
    raw = f"{arm} q05-q95 (raw)"
    out = {}
    for part in ("inner", "outer"):
        if part not in m:
            continue
        iv = m[part]["intervals"]
        out[part] = dict(
            coverage_m3_mondrian={st: iv[st].get(mond, {}).get("coverage_pct") for st in ("overall", "last third", "last 600 s")},
            width_m3_mondrian_s=iv["overall"].get(mond, {}).get("width_s"),
            coverage_raw={st: iv[st].get(raw, {}).get("coverage_pct") for st in ("overall", "last third", "last 600 s")},
            uncertainty_rank_spearman={k: v.get("within_tool_spearman_width_abs_error")
                                       for k, v in m[part]["uncertainty_vs_error"].items()},
            fresh_share_by_stage_pct=m[part].get("fresh_share_by_stage_pct"))
    out["operational"] = {k: v["summary"] for k, v in m["operational"].items()}
    out["hmm_stage_last"] = {u: round(h["stage_last"], 2) for u, h in m["internals"]["hmm"].items()}
    out["masking_outer_last_third_shift_s"] = {k: v.get("shift_by_stage_s", {}).get("last third")
                                              for k, v in m.get("masking_outer", {}).items()}
    out["masking_outer_mae_s"] = {k: v.get("mae_s") for k, v in m.get("masking_outer", {}).items()}
    return out


def f0(x):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.0f}"


def f2(x):
    return "n/a" if x is None else f"{x:.2f}"


def main():
    scope = sys.argv[1] if len(sys.argv) > 1 else "all"
    FINAL.mkdir(parents=True, exist_ok=True)
    out = {"arms": ARMS, "sources": D.SOURCES, "rule": __doc__.split("Selection rule")[1].split("Usage")[0].strip()}
    us_in = units("inner")
    out["inner"] = table(us_in)
    out["chosen"], out["choice_reason"] = select(out["inner"])
    print("INNER equal-tool MAE / MAPE:")
    for model, v in out["inner"]["overall"].items():
        print(f"  {model:12} MAE {v['mae_s']:6.0f}  MAPE {v['mape_pct']:6.1f}%  skill {v['skill_vs_elapsed']:+.3f}")
    print("choice:", out["choice_reason"])
    out["paired_inner"] = {f"{a}+M3 minus A1rw+M3": paired(us_in, a + "+M3", "A1rw+M3") for a in ARMS
                           if a + "+M3" in out["inner"]["overall"]}
    out["paired_inner"].update({f"{a} minus A1rw": paired(us_in, a, "A1rw") for a in ARMS if a in out["inner"]["overall"]})
    if scope == "all":
        us_out = units("outer")
        out["outer"] = table(us_out)
        out["paired_outer"] = {f"{a}+M3 minus A1rw+M3": paired(us_out, a + "+M3", "A1rw+M3") for a in ARMS
                               if a + "+M3" in out["outer"]["overall"]}
        out["paired_outer"].update({f"{a} minus A1rw": paired(us_out, a, "A1rw") for a in ARMS
                                    if a in out["outer"]["overall"]})
        out["paired_outer"].update({f"{a}+M3 minus Elapsed": paired(us_out, a + "+M3", "Elapsed") for a in ARMS
                                    if a + "+M3" in out["outer"]["overall"]})
        out["paired_outer"]["A1rw+M3 minus Elapsed"] = paired(us_out, "A1rw+M3", "Elapsed")
        out["per_tool_outer_mae_s"] = {m: {t: v["mae_s"] for t, v in per_tool(us_out, m, "overall").items()}
                                       for m in models_of(us_out)}
        print("OUTER equal-tool MAE / MAPE:")
        for model, v in out["outer"]["overall"].items():
            print(f"  {model:12} MAE {v['mae_s']:6.0f}  MAPE {v['mape_pct']:6.1f}%  skill {v['skill_vs_elapsed']:+.3f}")
    out["side"] = {"A1rw": side_metrics(BASE, "A1rw")}
    for a in ARMS:
        if (FINAL / D.arm_dir(a) / "metrics.json").exists():
            out["side"][a] = side_metrics(FINAL / D.arm_dir(a), a)
    (FINAL / "compare.json").write_text(json.dumps(out, indent=1))
    figures(out)
    print("wrote", FINAL / "compare.json")


def figures(out):
    fig = FINAL / "fig"
    fig.mkdir(exist_ok=True)
    for part in ("inner", "outer"):
        if part not in out:
            continue
        stages = ["overall", "first third", "middle third", "last third", "last 600 s"]
        models = [m for m in out[part]["overall"]]
        for key, label in (("mae_s", "equal-tool MAE (s)"), ("mape_pct", "equal-tool MAPE (%)")):
            groups = [(m, [out[part][st][m][key] for st in stages]) for m in models]
            bar_chart(fig / f"{key.split('_')[0]}_by_stage_{part}.svg", stages, groups,
                      title=f"{label} by life stage, {part} ({'40 fit-tool units' if part == 'inner' else '10 unseen tools'})",
                      ylabel=label)
    if "per_tool_outer_mae_s" in out:
        pt = out["per_tool_outer_mae_s"]
        tools = sorted(pt["A1rw+M3"], key=lambda t: int(t[1:]))
        show = ["A1rw+M3"] + [a + "+M3" for a in ARMS if a + "+M3" in pt] + ["Elapsed"]
        groups = [(m, [pt[m][t] for t in tools]) for m in show]
        bar_chart(fig / "per_tool_mae_outer.svg", tools, groups, title="Outer MAE per unseen tool", ylabel="MAE (s)")


if __name__ == "__main__":
    main()
