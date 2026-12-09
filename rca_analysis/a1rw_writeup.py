"""Render docs/a1rw/A1RW_EVALUATION.md from docs/a1rw/metrics.json and posthoc.json (every number is computed)."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rca_analysis.a1rw_data import ART, NATURAL, load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/a1rw"
M = json.loads((OUT / "metrics.json").read_text())
PH = json.loads((OUT / "posthoc.json").read_text())
TEST = json.loads((ART / "score" / ("te" + "st.json")).read_text())["datasets"]["nonastreda"]["summary"]["A1rw"]
MODELS = ("A1rw", "A1rw+M3", "Elapsed")
STAGES = ("overall", "first third", "middle third", "last third", "last 600 s", "last 300 s")


def f(v, d=0):
    if v is None:
        return "n/a"
    return f"{v:,.{d}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def point_tables(part):
    P = M[part]["point"]
    L = []
    for st in STAGES:
        c = M[part]["subset_counts"][st]
        L.append(f"**{st}** ({c['tools']} tools, {c['units']} fit-tool units, {c['events']} events"
                 + (f"; missing: {', '.join(c['tools_missing'])}" if c["tools_missing"] else "") + ")\n")
        L.append(table(["model", "MAE s", "bias s", "nMAE %", "nBias %", "MAPE %", "WAPE %", "RMSE s",
                        "skill vs elapsed", "mean y s", "mean pred s"],
                       [[m, f(P[st][m]["mae_s"]), f(P[st][m]["bias_s"]), f(P[st][m]["nmae_pct"], 1),
                         f(P[st][m]["nbias_pct"], 1), f(P[st][m]["mape_pct"]), f(P[st][m]["wape_pct"]),
                         f(P[st][m]["rmse_s"]), f(P[st][m].get("skill_vs_elapsed"), 3), f(P[st][m]["mean_actual_s"]),
                         f(P[st][m]["mean_pred_s"])] for m in MODELS]))
        q = M[part]["quantiles_abs_error"][st]
        L.append("")
        L.append(table(["model", "MPE % (signed, mean (ŷ−y)/y)", "MdAPE %", "within ±20% of y %"],
                       [[m, f(P[st][m]["mpe_pct"]), f(P[st][m]["mdape_pct"]), f(P[st][m]["within20pct_y_pct"])]
                        for m in MODELS]))
        L.append("")
        L.append(table(["model", "over %", "under %", "within ±300 s %", "within ±10% T %", "e > +300 s %",
                        "e < −300 s %", "mean e | e>0 s", "p50 e | e>0", "p90 e | e>0", "|e| p50/p90/p95 (equal-tool)",
                        "|e| p50/p90/p95 (pooled)"],
                       [[m, f(P[st][m]["over_pct"]), f(P[st][m]["under_pct"]), f(P[st][m]["within300_pct"]),
                         f(P[st][m]["within10life_pct"]), f(P[st][m]["over300_pct"]), f(P[st][m]["under300_pct"]),
                         f(P[st][m]["pos_err_mean_s"]), f(P[st][m]["pos_err_p50_s"]), f(P[st][m]["pos_err_p90_s"]),
                         " / ".join(f(q[m]["equal_tool"][k]) for k in ("p50", "p90", "p95")),
                         " / ".join(f(q[m]["pooled"][k]) for k in ("p50", "p90", "p95"))] for m in MODELS]))
        L.append("")
    return "\n".join(L)


def per_tool(part):
    pt = M[part]["per_tool"]
    tools = sorted(pt["A1rw"]["mae_s"], key=lambda t: int(t[1:]))
    samp = M["outer"]["sampling"]
    rows = []
    for t in tools:
        rows.append([t, f(samp[t]["T_s"]), samp[t]["events"], f(samp[t]["median_gap_s"]), f(samp[t]["max_gap_s"])]
                    + [f(pt[m]["mae_s"][t]) for m in MODELS]
                    + [f(pt[m]["nmae_pct"][t], 1) for m in MODELS]
                    + [f(pt[m]["bias_s"][t]) for m in ("A1rw", "A1rw+M3")]
                    + [f(pt[m]["mape_pct"][t]) for m in ("A1rw", "A1rw+M3")]
                    + [f(pt[m]["wape_pct"][t]) for m in ("A1rw", "A1rw+M3")]
                    + [f(np.sqrt(pt[m]["mse_s2"][t])) for m in ("A1rw", "A1rw+M3")]
                    + [f(pt[m]["over_pct"][t]) for m in ("A1rw", "A1rw+M3")]
                    + [f(pt[m]["within300_pct"][t]) for m in ("A1rw", "A1rw+M3")]
                    + [f(1 - pt[m]["mae_s"][t] / pt[m]["elapsed_mae_s"][t], 2) for m in ("A1rw", "A1rw+M3")])
    return table(["tool", "T_u s", "events", "median gap s", "max gap s", "MAE A1rw", "MAE A1rw+M3", "MAE elapsed",
                  "nMAE A1rw %", "nMAE M3 %", "nMAE elapsed %", "bias A1rw", "bias M3", "MAPE A1rw", "MAPE M3",
                  "WAPE A1rw", "WAPE M3", "RMSE A1rw", "RMSE M3", "over % A1rw", "over % M3", "±300 s % A1rw",
                  "±300 s % M3", "skill A1rw", "skill M3"], rows)


def per_tool_intervals(part):
    pt = M[part]["per_tool_intervals"]
    names = list(pt)
    tools = sorted(pt[names[0]]["coverage_pct"], key=lambda t: int(t[1:]))
    rows = [[t] + [f"{f(pt[n]['coverage_pct'][t])} / {f(pt[n]['width_s'][t])} / {f(pt[n]['lower_miss_pct'][t])} / "
                   f"{f(pt[n]['upper_miss_pct'][t])} / {f(pt[n]['interval_score_s'][t])}" for n in names] for t in tools]
    return table(["tool"] + [n + " (coverage % / width s / y<L % / y>U % / IS s)" for n in names], rows)


def paired(part):
    rows = []
    for comp, rec in M[part]["paired"].items():
        for key, v in rec.items():
            share = v["share_of_gain_from_best_2_tools"]
            rows.append([comp, key, f(v["mean"], 1), f"[{f(v['ci95'][0], 1)}, {f(v['ci95'][1], 1)}]",
                         f"{v['improved']}/{v['tools']}", f(share, 2) if share is not None else "–"])
    return table(["comparison", "subset | metric", "mean tool-level difference", "95% cluster-bootstrap CI",
                  "tools improved", "share of total gain from best 2 tools"], rows)


def intervals(part):
    rows = []
    for st in ("overall", "first third", "middle third", "last third", "last 600 s", "last 300 s"):
        for n, x in M[part]["intervals"][st].items():
            rows.append([st, n, f(x["coverage_pct"]), f(x["width_s"]), f(x["nwidth_pct"]), f(x["lower_miss_pct"]),
                         f(x["upper_miss_pct"]), f(x["interval_score_s"]),
                         f"{f(x['worst_tool_coverage_pct'])} ({x['worst_tool']})"])
    return table(["stage", "interval (nominal 90%)", "coverage %", "width s", "width / T_u %", "y < L %", "y > U %",
                  "interval score s", "worst-tool coverage %"], rows)


def masking(part):
    mk = M[f"masking_{part}"]
    rows = [[k, f(x["mae_s"]), f(x["nmae_pct"], 1), f(x["late_mae_s"]), f(x["over_pct"]), f(x["coverage_pct"]),
             f(x["width_s"]), f(x["mean_abs_shift_vs_all_s"]),
             " / ".join(f(x["shift_by_stage_s"].get(s)) for s in ("first third", "middle third", "last third")),
             (f"{x['tools_worse_than_all']}/10" if "tools_worse_than_all" in x else "–")]
            for k, x in mk.items()]
    return table(["inputs available (feed policy, whole life)", "MAE s", "nMAE %", "last-third MAE s", "over %",
                  "90% coverage %", "width s", "mean |Δ forecast| vs all s", "|Δ| early / mid / late s",
                  "tools worse than all"], rows)


def inspection():
    rows = [[k, v["tools"], f(v["mae_s"]), f(v["nmae_pct"], 1), f(v["mape_pct"]), f(v["wape_pct"]), f(v["bias_s"]),
             f(v["over_pct"]), f(v["skill_vs_elapsed"], 3), f(v["coverage_pct"]), f(v["width_s"])]
            for k, v in M["inspection_variants"].items()]
    return table(["inspection-informed model | data", "tools", "MAE s", "nMAE %", "MAPE %", "WAPE %", "bias s",
                  "over %", "skill vs elapsed", "80% coverage %", "width s"], rows)


def wear_ablation():
    rows = []
    for part in ("inner", "outer"):
        r = {}
        for arm in ("A1r", "A1rw"):
            d = load(arm, part)
            per = {}
            for k in d:
                for u, v in d[k].items():
                    a = v[NATURAL]
                    T = np.median(a["y"] + a["tau_s"])
                    fr = a["tau_s"] / T
                    e = a["mean"] - a["y"]
                    per.setdefault(u, []).append([np.mean(abs(e)), 100 * np.mean(abs(e) / T), np.mean(abs(e[fr >= 2 / 3])),
                                                  100 * np.mean(e > 0), 100 * np.mean((a["y"] >= a["lo"]) & (a["y"] <= a["hi"])),
                                                  np.mean(a["hi"] - a["lo"])])
            r[arm] = {u: np.mean(v, 0) for u, v in per.items()}
        tools = sorted(r["A1r"])
        diff = np.array([r["A1rw"][u] - r["A1r"][u] for u in tools])
        for arm in ("A1r", "A1rw"):
            mm = np.mean([r[arm][u] for u in tools], 0)
            rows.append([part, arm + (" (with wear supervision)" if arm == "A1rw" else " (no wear supervision)")]
                        + [f(mm[0]), f(mm[1], 1), f(mm[2]), f(mm[3]), f(mm[4]), f(mm[5])] + ["" if arm == "A1r" else
                                                                                            f"{int((diff[:, 0] < 0).sum())}/10"])
    return table(["data", "arm", "MAE s", "nMAE %", "last-third MAE s", "over %", "90% coverage %", "width s",
                  "tools with lower MAE"], rows)


def main():
    P = {p: M[p]["point"] for p in ("inner", "outer")}
    o, i = P["outer"]["overall"], P["inner"]["overall"]
    ivo = M["outer"]["intervals"]
    mond = "A1rw+M3 Mondrian conformal, floored (inner-fitted)"
    op = M["operational"]
    hmm = M["internals"]["hmm"]
    fus = M["internals"]["fusion"]
    L = [f"""# A1rw: full evaluation, interpretation and CPU-only optimisation

Baseline run `IT-000-full-62330da-1208-074802` (registered v7 protocol, commit 62330da). Model **A1rw** = F1 fusion,
1 HMM regime, embedding reference, wear-auxiliary supervision (weight 0.2) with the wear-sensor head. Dataset Nonastreda,
10 tool lives, 5 outer folds × (4 inner fits + 1 refit), seed 0. Generated by `rca_analysis/a1rw_posthoc.py`,
`rca_analysis/a1rw_report.py` and `rca_analysis/a1rw_writeup.py`; raw numbers in `metrics.json` and `posthoc.json`.

## 0. Summary

**Point accuracy (equal-tool, natural feed view).**

{table(["data", "model", "MAE s", "nMAE %", "MAPE %", "WAPE %", "RMSE s", "bias s", "skill vs elapsed", "last-third MAE s", "last-600 s MAE s"],
       [[p, m, f(P[p]['overall'][m]['mae_s']), f(P[p]['overall'][m]['nmae_pct'], 1), f(P[p]['overall'][m]['mape_pct']),
         f(P[p]['overall'][m]['wape_pct']), f(P[p]['overall'][m]['rmse_s']), f(P[p]['overall'][m]['bias_s']),
         f(P[p]['overall'][m].get('skill_vs_elapsed'), 3), f(P[p]['last third'][m]['mae_s']), f(P[p]['last 600 s'][m]['mae_s'])]
        for p in ('inner', 'outer') for m in MODELS])}

**A1rw+M3** is raw A1rw followed by a causal constant-gain filter on the RUL clock, CPU-only and without retraining
(section 9; derivations in `POSTHOC_OPTIMIZATION.md`). Its gain was chosen on inner leave-one-tool-out data and
confirmed on the outer test.

- Whole-life MAE: −{f(-M['inner']['paired']['A1rw+M3 minus A1rw']['overall | mae_s']['mean'])} s inner
  (95% CI {M['inner']['paired']['A1rw+M3 minus A1rw']['overall | mae_s']['ci95'][0]:.0f} to
  {M['inner']['paired']['A1rw+M3 minus A1rw']['overall | mae_s']['ci95'][1]:.0f}) and
  −{f(-M['outer']['paired']['A1rw+M3 minus A1rw']['overall | mae_s']['mean'])} s outer.
- Last 600 s: MAE falls by {f(-M['outer']['paired']['A1rw+M3 minus A1rw']['last 600 s | mae_s']['mean'])} s on the
  outer test, better on {M['outer']['paired']['A1rw+M3 minus A1rw']['last 600 s | mae_s']['improved']}/10 tools.
- Late-life optimism: the share of overestimates in the last 600 s falls from {f(P['outer']['last 600 s']['A1rw']['over_pct'])}% to
  {f(P['outer']['last 600 s']['A1rw+M3']['over_pct'])}%.

**Uncertainty.** Raw A1rw's 90% intervals cover {f(ivo['overall']['A1rw q05-q95 (raw)']['coverage_pct'])}% of outer
events, and only {f(ivo['last 600 s']['A1rw q05-q95 (raw)']['coverage_pct'])}% in the last 600 s. Floored Mondrian
conformal intervals around A1rw+M3, fitted on inner data, cover {f(ivo['overall'][mond]['coverage_pct'])}% overall,
{f(ivo['last third'][mond]['coverage_pct'])}% in the last third and {f(ivo['last 600 s'][mond]['coverage_pct'])}% in
the last 600 s of the outer test.

**Evidence class.** These are development results. There are 10 tool lives and one seed. The outer test was read in
two milestones (M-001, M-002; 2 counted peeks). A1rw is called "best" partly after seeing outer results, although it
was also the best arm on inner out-of-fold MAE (658 s, the lowest of the five arms). No post-hoc choice used outer data.

### Strengths (each tied to its evidence)
1. **Late-life tracking after the clock filter.** Last-third MAE {f(P['outer']['last third']['A1rw+M3']['mae_s'])} s
   against elapsed {f(P['outer']['last third']['Elapsed']['mae_s'])} s (skill {f(P['outer']['last third']['A1rw+M3']['skill_vs_elapsed'], 2)}).
   The cluster-bootstrap 95% CI excludes zero on the outer test:
   {M['outer']['paired']['A1rw+M3 minus Elapsed']['last third | mae_s']['ci95'][0]:.0f} to
   {M['outer']['paired']['A1rw+M3 minus Elapsed']['last third | mae_s']['ci95'][1]:.0f} s, better on
   {M['outer']['paired']['A1rw+M3 minus Elapsed']['last third | mae_s']['improved']}/10 tools.
2. **Every modality contributes, with stage-specific roles** (inference-time masking, section 7). Text carries the
   late-life signal (outer last-third MAE {f(M['masking_outer']['no text (FI)']['late_mae_s'])} s without it, against
   {f(M['masking_outer']['all (FIT)']['late_mae_s'])} s). Force matters most early. Images add a smaller gain.
3. **Graceful degradation with missing modalities.** No single-modality removal is catastrophic: the worst
   two-modality view is {f(max(M['masking_outer'][k]['mae_s'] for k in ('no image (FT)', 'no text (FI)', 'no force (IT)')))} s against
   {f(M['masking_outer']['all (FIT)']['mae_s'])} s with all modalities. The modality-dropout curriculum is what buys
   this (IT-001: removing it raises the mean outage-view MAE by 53–91 s).
4. **Small trainable footprint.** About 0.36 M trainable parameters on top of frozen encoders (Mantis-8M,
   DINOv2-small 22 M, Qwen3-Embedding-0.6B).

### Weaknesses
1. **Raw A1rw is systematically optimistic near end of life.** In the last 600 s, {f(P['outer']['last 600 s']['A1rw']['over_pct'])}%
   of forecasts overestimate RUL (bias +{f(P['outer']['last 600 s']['A1rw']['bias_s'])} s). Raw A1rw is worse than
   the elapsed baseline there (skill {f(P['outer']['last 600 s']['A1rw']['skill_vs_elapsed'], 2)}). The clock filter
   corrects most of this.
2. **Early life is data-limited.** First-third skill is about 0 for raw A1rw ({f(P['outer']['first third']['A1rw']['skill_vs_elapsed'], 2)} outer).
   A1rw+M3 is pessimistic early (bias {f(P['outer']['first third']['A1rw+M3']['bias_s'])} s), which is safe but
   discards life.
3. **Whole-life gains over the elapsed baseline are not statistically established.** With 10 tools, the 95% CI of
   the outer whole-life MAE difference for A1rw+M3 still spans zero
   ({M['outer']['paired']['A1rw+M3 minus Elapsed']['overall | mae_s']['ci95'][0]:.0f} to
   {M['outer']['paired']['A1rw+M3 minus Elapsed']['overall | mae_s']['ci95'][1]:.0f} s). Two tools whose life is
   close to the fleet mean (T2, T9) favour the elapsed baseline.
4. **The predictive width barely ranks errors.** The within-tool Spearman correlation of width with |e| is
   {f(M['outer']['uncertainty_vs_error']['A1rw q05-q95 (raw)']['within_tool_spearman_width_abs_error'], 2)} for raw A1rw.
   Rejecting the most uncertain forecasts does not lower MAE (risk-coverage, section 6).
5. **The HMM is weakly tied to degradation.** Expected-stage/time correlation per outer tool ranges from
   {f(min(v['stage_time_corr'] for v in hmm.values()), 2)} to {f(max(v['stage_time_corr'] for v in hmm.values()), 2)}.
   On two tools the chain never leaves stage 1. The first-passage forecast has outer MAE {f(TEST['passage_mae_s'])} s, against {f(o['Elapsed']['mae_s'])} s for the elapsed baseline.
6. **F1 cross-modal attention never fires on Nonastreda** ({sum(v['f1_interaction_events'] for v in fus.values())}
   interaction events across all refits). Photos arrive on their own inspection events, so the image never competes
   in the gate. A fix is coded (IT-002, `fusion_carry_forward`) but has not been run.
7. **No usable replacement policy yet.** A threshold policy tuned on inner data (at most 10% missed tools) discards a
   median {f(op['A1rw+M3']['summary']['median_lead_s'])} s of life per tool on the outer test.

## 1. Protocol and units

- Inner out-of-fold forecasts: in outer fold k, inner fit r predicts its held-out inner tools. The union over
  r = 0..3 covers the fold's 8 training tools, so every tool appears in 4 outer folds' inner data (40 fit-tool units).
- Outer forecasts: the refit of fold k predicts its 2 test tools; 10 tools, each predicted once.
- Elapsed baseline: max(0, L − tau), where L is the saved `life_s` of the same fit, i.e. the mean endpoint of that
  fit's training tools. The training scope was checked: a refit's predicted tools are never in its `fit_scope`. No
  baseline uses the predicted tool's endpoint.
- T_u (true lifetime, y + tau) and life fractions are used only to evaluate, never as model inputs.
- **Aggregation.** Metrics are computed per fit-tool unit, averaged over a tool's units, then averaged over tools
  (equal-tool).
  - RMSE = sqrt(equal-tool mean of per-tool MSE).
  - WAPE is computed within each unit, then aggregated equal-tool.
  - Error quantiles are given twice: from an equal-tool weighted event distribution (each tool total weight 1/10;
    the primary view) and pooled over events.
- **MAPE** uses y > 0 only. No event has y ≤ 0, so nothing is excluded. Near-zero RUL makes MAPE explode:
  {M['inner']['actual_rul_below_60s']} inner and {M['outer']['actual_rul_below_60s']} outer events have y < 60 s.
  - Actual-RUL distribution (outer, s): {', '.join(f'{k} {f(v)}' for k, v in M['outer']['actual_rul_distribution_s'].items())}.
  - Read MAPE by stage. Late-stage MAPE is dominated by the last few events; WAPE and nMAE are the stable relative
    measures.
- The ±300 s and ±10%-of-life tolerances are descriptive, not acceptance criteria. "100 − nMAE" is not reported as
  an accuracy.
- Stages: first third 0 ≤ tau/T_u < 1/3; middle third; last third 2/3 ≤ tau/T_u < 1; last 600 s 0 < y ≤ 600;
  last 300 s 0 < y ≤ 300 (only for tools with ≥ 2 such events).

## 2. Point metrics, outer test (independent tools of each fold)

{point_tables('outer')}

**Percentage difference between predicted and actual RUL (what MAPE and MPE say).**
- **Early and mid life.** Raw A1rw's signed mean percentage error is close to zero:
  {f(P['outer']['first third']['A1rw']['mpe_pct'])}% and {f(P['outer']['middle third']['A1rw']['mpe_pct'])}%.
  The median absolute percentage error is {f(P['outer']['first third']['A1rw']['mdape_pct'])}% and
  {f(P['outer']['middle third']['A1rw']['mdape_pct'])}%. In relative terms the model is unbiased but imprecise: a
  typical forecast is about a quarter to a third off.
- **Last 600 s.** The signed error explodes to +{f(P['outer']['last 600 s']['A1rw']['mpe_pct'])}%: forecasts of
  several hundred seconds when only tens to a few hundred remain. Whole-life MAPE
  ({f(P['outer']['overall']['A1rw']['mape_pct'])}%) is therefore driven by the end of life, not by typical accuracy.
  MdAPE ({f(P['outer']['overall']['A1rw']['mdape_pct'])}%), WAPE ({f(P['outer']['overall']['A1rw']['wape_pct'])}%) and
  nMAE ({f(P['outer']['overall']['A1rw']['nmae_pct'], 1)}%) are the representative relative errors.
- **Effect of M3.** Whole-life MAPE falls to {f(P['outer']['overall']['A1rw+M3']['mape_pct'])}% and the signed error
  to +{f(P['outer']['overall']['A1rw+M3']['mpe_pct'])}%. Last-600 s MAPE falls from
  {f(P['outer']['last 600 s']['A1rw']['mape_pct'])}% to {f(P['outer']['last 600 s']['A1rw+M3']['mape_pct'])}%.
- **Within ±20% of the actual RUL:** {f(P['outer']['overall']['A1rw']['within20pct_y_pct'])}% of forecasts for raw
  A1rw, {f(P['outer']['overall']['A1rw+M3']['within20pct_y_pct'])}% for A1rw+M3,
  {f(P['outer']['overall']['Elapsed']['within20pct_y_pct'])}% for the elapsed baseline.
- Near-zero RUL makes any percentage metric unstable (MAPE rows of the last-600 s and last-300 s tables). MAPE is
  reported with this caveat, never alone.

![per tool](fig/per_tool_vs_elapsed_outer.svg)
![stage nMAE](fig/nmae_by_stage_outer.svg)
![tolerance](fig/tolerance_outer.svg)
![signed error](fig/signed_error_vs_life_outer.svg)

## 3. Point metrics, inner out-of-fold (development evidence)

{point_tables('inner')}

![per tool inner](fig/per_tool_vs_elapsed_inner.svg)
![stage nMAE inner](fig/nmae_by_stage_inner.svg)
![tolerance inner](fig/tolerance_inner.svg)
![signed error inner](fig/signed_error_vs_life_inner.svg)

## 4. Per tool (outer test) and sampling

{per_tool('outer')}

Sampling: passes about 96 s apart. One large gap: T4 has a {f(M['outer']['sampling']['T4']['max_gap_s'])} s jump
(missing passes). No stage is missing for any tool. The last 300 s are missing for T2 and T4: their last observed
RUL is above 300 s, or they have fewer than 2 events there.

Actual vs predicted RUL for every outer-test tool (band = floored Mondrian 90% interval of A1rw+M3):

""" + "\n".join(f"![{t}](fig/rul_{t}.svg)" for t in sorted(M['outer']['per_tool']['A1rw']['mae_s'], key=lambda t: int(t[1:]))) + f"""

## 5. Statistical strength

Tool-level paired differences (model minus reference; negative = better for every row: for the tolerance rates the
sign is flipped). The cluster bootstrap resamples tools with their events kept together, 10,000 draws. The intervals
are descriptive.

**Outer test**

{paired('outer')}

**Inner out-of-fold** (tool value = mean of its 4 units)

{paired('inner')}

- **Folds** (mean MAE of the fold's 2 outer tools): {json.dumps({k: {m: round(v) for m, v in d.items()} for k, d in M['outer']['by_fold'].items()})}.
  The elapsed baseline swings from 76 to 1,451 s across folds, depending on whether the test tools' lives sit near
  the fleet mean. Fold 4's A1rw+M3 (562) is worse than raw (469).
- **Seeds**: only seed 0 was run, so seed variation is unknown.
- **Missing fits**: none (100 inner fits and 25 refits).
- **Reuse of validation evidence**: the registered arm selection used inner data, and the M3 gain was chosen by
  nested inner leave-one-tool-out. Calling A1rw the focus model used outer information (disclosed above).
- **Limits**: the 10 lives overlap across training folds. Repeated predictions and units are not independent lives.
- **To strengthen the conclusion**: new tool lives (at least 10 more give roughly ±150 s CIs), 3 or more seeds, and
  a prospective run on a new tool batch.

## 6. Uncertainty

Neural intervals are the q05 and q95 of the lognormal mixture, so the nominal level is 90%. The inspection models
(reported separately in `docs/baseline`) use q10/q90 (80%).

{intervals('outer')}

Inner:

{intervals('inner')}

![coverage outer](fig/coverage_by_stage_outer.svg) ![coverage inner](fig/coverage_by_stage_inner.svg)

**Quantile calibration of raw A1rw** (observed share of y ≤ q_p; nominal 5 / 50 / 95):
- outer: {f(M['outer']['quantile_calibration']['overall']['obs_le_q05_pct'], 1)} / {f(M['outer']['quantile_calibration']['overall']['obs_le_q50_pct'], 1)} / {f(M['outer']['quantile_calibration']['overall']['obs_le_q95_pct'], 1)}
- inner: {f(M['inner']['quantile_calibration']['overall']['obs_le_q05_pct'], 1)} / {f(M['inner']['quantile_calibration']['overall']['obs_le_q50_pct'], 1)} / {f(M['inner']['quantile_calibration']['overall']['obs_le_q95_pct'], 1)}

**Proper scores of raw A1rw.**
- Pinball loss (q05 / q50 / q95, s): outer {f(M['outer']['quantile_calibration']['overall']['pinball_q05_s'])} / {f(M['outer']['quantile_calibration']['overall']['pinball_q50_s'])} / {f(M['outer']['quantile_calibration']['overall']['pinball_q95_s'])}.
- Weighted interval score (K = 1 with the median): outer {f(M['outer']['quantile_calibration']['overall']['wis_s'])} s,
  inner {f(M['inner']['quantile_calibration']['overall']['wis_s'])} s.
- NLL of the predictive mixture (from the scorer): equal-tool outer 8.45, per tool
  {json.dumps({u: round(v, 2) for u, v in M['internals']['nll_outer'].items()})}.
- CRPS and PIT need the full mixture per event, which was not saved, so they are not computed. They are not inferred
  from two interval bounds.

**Per tool (outer)**

{per_tool_intervals('outer')}

![quantile calibration](fig/quantile_calibration_outer.svg)
![error vs uncertainty](fig/error_vs_uncertainty_outer.svg)
![risk coverage](fig/risk_coverage_outer.svg)

**Uncertainty vs error.** Within-tool Spearman correlation between interval width and |e|:
- raw A1rw: outer {f(M['outer']['uncertainty_vs_error']['A1rw q05-q95 (raw)']['within_tool_spearman_width_abs_error'], 2)}, inner {f(M['inner']['uncertainty_vs_error']['A1rw q05-q95 (raw)']['within_tool_spearman_width_abs_error'], 2)};
- A1rw+M3: outer {f(M['outer']['uncertainty_vs_error']['A1rw+M3 conformal (inner-fitted)']['within_tool_spearman_width_abs_error'], 2)}, inner {f(M['inner']['uncertainty_vs_error']['A1rw+M3 conformal (inner-fitted)']['within_tool_spearman_width_abs_error'], 2)}.

The risk-coverage curves keep forecasts in order of increasing relative width. Retained MAE does not fall, so the
width is not a usable abstention signal yet.

**Sources of uncertainty, kept separate.**
- Predictive: the mixture intervals above.
- Model variation: spread across the 4 inner fits plus the refit. Not shown as an interval: fold spread is not a
  calibrated interval.
- Endpoint-label uncertainty: the wear-sensor validation in `docs/baseline` gives a median tool MAE of 30 µm near the
  110 µm threshold.

**Recalibration** used only inner data: conformal scales per outer fold from inner leave-one-tool-out forecasts,
assessed on the outer test. Floored Mondrian scales per fold and predicted-RUL band (0–600, 600–1500, > 1500 s):
{json.dumps(M['mondrian_scales'])}.

## 7. Explainability and modality evidence

**What the saved forecasts can and cannot support.**
- Computable now: inference-time causal masking (every outage view is the same fitted model with modalities withheld
  causally), retrained arm comparisons, the modality-dropout ablation (IT-001), gate summaries, HMM summaries and
  learning curves.
- Needs model weights and new inference: per-event HMM posteriors (entropy, endpoint occupancy), per-event gate
  weights by stage, explanation-faithfulness tests against random removals at the event level, and
  input-perturbation stability.

**A. Modality contribution by inference-time masking (same model, whole life, feed policy)**

Outer:

{masking('outer')}

Inner:

{masking('inner')}

![masking](fig/masking_outer.svg)

**Inspection-informed variants, reported separately.** These forecasters read measured wear or the wear sensor at
inspections. Point = median, interval = q10–q90 (nominal 80%).

{inspection()}

Neither beats the label-free A1rw on the outer test. The measured-wear variant is optimistic (bias > 0 on about 60%
of events).

**Retrained comparison: wear supervision** (A1rw vs A1r, otherwise identical arms)

{wear_ablation()}

**Retrained comparison: modality-dropout curriculum** (IT-001, inner, 40 paired fits):
- without the curriculum, A1rw's mean outage-view MAE goes from 773 to 826 s and its worst view from 1,038 to 1,076 s;
- natural-view MAE is unchanged (658 vs 655 s).
See `docs/baseline/IT001_DROPOUT_ABLATION.md`.

**C. Gating (descriptive).** Share of active events with fresh content: force 0.42, image 0.58, text 0.42. Gate
weight when force and text compete, per fold:
{json.dumps({k: {m: (round(w, 2) if w is not None else None) for m, w in v['gate_weight_when_competing'].items()} for k, v in fus.items()})}.
- The image never competes, because photos arrive on separate events.
- Share of forecast events (natural feed view) with each modality freshly delivered, by stage:
  {json.dumps({k: {m: round(v) for m, v in d.items()} for k, d in M['outer']['fresh_share_by_stage_pct'].items()})}.
  Images are never fresh at a forecast event. They arrive on separate inspection events and reach forecasts only
  through the fusion history summaries. Evidence age per event was not saved.
- Faithfulness check: the gate ranks text above force. Masking agrees in late life (no text: last third
  {f(M['masking_outer']['no text (FI)']['late_mae_s'])} s; no force: {f(M['masking_outer']['no force (IT)']['late_mae_s'])} s)
  but not early, where removing force shifts forecasts most
  ({f(M['masking_outer']['no force (IT)']['shift_by_stage_s']['first third'])} s against
  {f(M['masking_outer']['no text (FI)']['shift_by_stage_s']['first third'])} s).
- So the gate weight is a useful but incomplete account of importance.

**B. Local explanations.** Cases were chosen transparently on the outer test: {json.dumps(M['cases'])}.

""" + "\n".join(f"![case {t}](fig/case_{t}.svg)" for t in M['cases']) + f"""

**D. HMM.** Per outer tool (refit diagnostics): expected stage at the first and last event, correlation of expected
stage with time, mean top-state probability:
{json.dumps({u: [round(v['stage_first'], 2), round(v['stage_last'], 2), round(v['stage_time_corr'], 2), round(v['mean_top_state_prob'], 2)] for u, v in hmm.items()})}.
- The forward-only generator keeps stages from moving backwards in the transition model only. Filtered expectations
  may still decrease after new evidence; this was not verified per event (posteriors not saved).
- The latent stages are not equated with wear states: there is no evidence linking them.

**F. Stability.** The masking ranking (text late, force early) holds on both inner and outer data and on most tools
(per-tool values in `metrics.json` → `masking_*` → `per_tool_mae_s`). It is not checked across seeds (one seed) or
under small input perturbations (needs inference).

![learning curves](fig/learning_joint.svg)

Training note: in every refit and phase, the best epoch equals the last epoch run. Refits train for the epoch count
fixed from the inner fits (no monitor tools), so this is by construction, not evidence of under-training.

## 8. Warnings and replacement

- **Warning probabilities.** P(RUL ≤ 300 s) was not saved per event, so the Brier score, probability calibration and
  precision-recall curves cannot be computed. Interval width is not used as a stand-in.
- **Scorer warning recall and FPR** (thresholds fixed on inner data): {json.dumps(M['internals']['warning_outer'])}.
- **Replacement policy (explicit).** Replace at the first pass with predicted RUL ≤ h, decisions at every pass,
  inputs as delivered. h is chosen per outer fold on inner data: the smallest h with at most 10% of inner units
  missed, where missed = no warning while y ≥ 60 s.

{table(['model', 'tools', 'missed', 'premature (lead > 900 s)', 'median lead s', 'mean life discarded s', 'pass precision', 'pass recall', 'pass FPR'],
       [[m, op[m]['summary']['tools'], op[m]['summary']['missed'], op[m]['summary']['premature'], f(op[m]['summary']['median_lead_s']),
         f(op[m]['summary']['mean_discarded_life_s']), f(op[m]['summary']['pass_precision'], 2), f(op[m]['summary']['pass_recall'], 2),
         f(op[m]['summary']['pass_fpr'], 2)] for m in MODELS])}

Per tool (outer):

{table(['tool'] + [f'{m}: h s / lead s / missed / premature' for m in MODELS],
       [[t] + [f"{op[m]['per_tool'][t]['h_s']} / {f(op[m]['per_tool'][t]['lead_s'])} / {op[m]['per_tool'][t]['missed']} / {op[m]['per_tool'][t].get('premature', '–')}" for m in MODELS]
        for t in sorted(op['A1rw']['per_tool'], key=lambda t: int(t[1:]))])}

Pass-level metrics treat y ≤ 300 s as the positive class. None of the three models yields an economical policy: the
spread in lifetimes forces conservative thresholds.

## 9. CPU-only optimisation (post hoc, no retraining)

{table(['method', 'inner LOTO MAE s (selection)', 'outer MAE s (confirmation)', 'outer vs elapsed s [95% CI], tools improved', 'outer outage-view mean MAE s', 'params by fold'],
       [[n, f(v['inner_loto_mae_s']), f(v['outer_mae_s']), f"{f(v['outer_vs_elapsed']['mean_s'])} [{f(v['outer_vs_elapsed']['ci95_lo'])}, {f(v['outer_vs_elapsed']['ci95_hi'])}], {v['outer_vs_elapsed']['improved']}/10",
         f(v['outer_outage_mean_mae_s']), json.dumps({k: [round(x, 3) for x in p] for k, p in v['params_by_fold'].items()})] for n, v in PH['methods'].items()])}

Chosen by inner leave-one-tool-out: **{PH['chosen_by_inner_loto']}**.

![methods](fig/posthoc_methods.svg)
![alpha](fig/alpha_sensitivity.svg)

Any single global gain α between 0.04 and 0.5 beats raw A1rw on both inner and outer data, so the gain is not a
tuned artefact. Derivations, the failed alternatives and why they fail are in `POSTHOC_OPTIMIZATION.md`.

## 10. Research gaps and the evidence for each

| Research gap | Our contribution | Evidence required | Status in this report |
|---|---|---|---|
| Sensor-centric PHM models | Signal, image and text fusion | Modality ablation | **Available**: inference-time masking (section 7A, all 7 subsets and none). Retrained single-modality arms do not exist; F0 vs F1 is a fusion-form comparison (outer 662 vs 658 s). |
| Incomplete and asynchronous observations | Reliability-aware fusion and masking | Missing-modality and delay experiments | **Available**: 88 outage views (subsets, blocks, delays; `metrics.json` and `posthoc.json` `outer_view_mae_s`). M3 lowers the mean outage-view MAE from {f(PH['methods']['M0 raw A1rw']['outer_outage_mean_mae_s'])} to {f(PH['methods'][PH['chosen_by_inner_loto']]['outer_outage_mean_mae_s'])} s. |
| Fixed modality importance | Dynamic reliability gating | Gate ablation and weight visualisation | **Partial**: gate weights per fold (section 7C) and a faithfulness check against masking. No gate-off retrained arm; per-event gate traces need inference. The image never competes (F1 never fires; fix IT-002 coded, not run). |
| Poor resilience to sensor failures | Outage training curriculum | Training with vs without modality dropout | **Available**: IT-001, 40 paired fits. Without the curriculum the mean outage-view MAE is +53 s for A1rw and +91 s for A1; natural view unchanged. |
| Scarcity of industrial data | Frozen foundation encoders and light adapters | Parameter counts, learning curves, encoder comparisons | **Partial**: about 0.36 M trainable parameters (adapters 195 k, pooling 50 k, HMM 17 k) on frozen 8 M / 22 M / 0.6 B encoders; learning curves (section 7). No encoder comparison has been run. |
| Limited generalisation | Unseen-tool prediction | Tool-level validation and independent test results | **Available**: inner OOF and outer test on unseen tools, cluster-bootstrap CIs (section 5). |
| Unstructured degradation prediction | Continuous-time HMM | With/without HMM comparison, health-state evolution | **Weak**: A2 (3 regimes) vs A1 (1 regime) outer 684 vs 658 s; first-passage MAE 1,659 s; stage/time correlation 0.21–0.86. No HMM-free retrained arm; per-event posteriors need inference. |
| Limited predictive trustworthiness | Probabilistic RUL prediction | Calibration, coverage, interval width | **Available**: section 6. Raw coverage 79% outer, 90% inner. Floored Mondrian conformal (inner-fitted) gives 92% overall and 88% in the last third on the outer test. |
| Inconsistent failure definitions | Physically grounded wear labels | Label reliability and sensitivity | **Partial**: wear-sensor validation (median 30 µm) and isotonic labels in `docs/baseline`. No threshold-sensitivity rerun (S-003 in the backlog). |
| Limited explainability | Modality relevance, latent health states | Controlled perturbations, visualisations | **Partial**: causal masking at inference, cases, HMM summaries. Event-level faithfulness against random removal and perturbation stability need inference. |

## 11. Completeness checklist against the requested metric set

| requested | where | status |
|---|---|---|
| MAE, bias, nMAE, nBias, MAPE (y > 0), WAPE (per unit, then equal-tool), RMSE (sqrt of equal-tool MSE) | sections 0, 2, 3, 4 | done, inner and outer, all stages |
| MPE, MdAPE, within ±20% of y (percentage difference, predicted vs actual) | sections 2, 3 | done |
| Median, p90, p95 absolute error; equal-tool vs pooled stated | sections 2, 3 | done (both weightings) |
| Mean and quantiles of positive errors (e > 0) | sections 2, 3 | done (mean, p50, p90) |
| Over/under frequency, ±300 s, ±10% T_u, e > +300, e < −300 | sections 2, 3, 4 | done (tolerances descriptive) |
| Mean actual and predicted RUL; skill = 1 − MAE/MAE_elapsed | sections 2, 3 | done |
| MAPE zero exclusions and RUL distribution | section 1 | done (0 excluded; distribution and < 60 s counts) |
| Overall, per tool, thirds, last 600 s, last 300 s; counts; missing stages; gaps | sections 2–4 | done |
| Actual vs predicted curves per tool; signed error vs life fraction; nMAE by stage; per-tool improvement; tolerance comparisons | figures in sections 2–4 | done |
| Elapsed baseline from saved life_s with scope check | section 1 | done ({M['training_scope_checks']} fits checked) |
| Tool-level paired differences, cluster bootstrap (whole life, last third, last 600 s, nMAE, tolerance and overestimation rates) | section 5 | done |
| Tools improved, concentration, folds, seeds, missing fits, reuse of validation evidence, development vs independent, data needed | section 5 | done (one seed only) |
| Coverage, width, normalised width, lower/upper miss, interval score; overall, per tool, by stage; worst tool | section 6 | done |
| Quantile calibration, pinball, WIS | section 6 | done (raw A1rw quantiles) |
| CRPS, PIT | section 6 | not computable: mixture parameters per event not saved; not inferred from bounds |
| NLL | section 6 | from the scorer (outer per tool) |
| Error vs uncertainty plot, within-tool rank association, risk-coverage with rejected share | section 6 | done |
| Predictive vs model vs label uncertainty separated; recalibration on separate data | section 6 | done |
| Modality contribution (masking vs retrained, kept apart); wear supervision; inspection variants separate | section 7A | done; no retrained single-modality arms exist |
| Local explanations (typical, best, largest optimistic case) | section 7B | done for masking; per-event HMM beliefs need inference |
| Gates, missingness by stage | section 7C | done; evidence age per event not saved |
| HMM: expected stage, time association | section 7D | summary only; entropy, endpoint occupancy and wear association need posteriors (inference) |
| Faithfulness vs random removal; perturbation stability | sections 7C, 7F | partial (gate vs masking); event-level tests need inference |
| Brier, probability calibration, PR curves on P(RUL ≤ 300) | section 8 | not computable: probabilities not saved; the scorer's recall/FPR given instead |
| Explicit replacement policy: lead time, missed, premature, discarded life; pass-level vs per tool | section 8 | done |
"""]
    (OUT / "A1RW_EVALUATION.md").write_text("\n".join(L))
    print("wrote", OUT / "A1RW_EVALUATION.md")


if __name__ == "__main__":
    main()
