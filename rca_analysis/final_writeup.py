"""Render docs/final/FINAL_MODEL.md from docs/final/compare.json, docs/a1rw/hmm_wear_poc.json and the per-arm metrics."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "docs/final"
C = json.loads((FINAL / "compare.json").read_text())
POC = json.loads((ROOT / "docs/a1rw/hmm_wear_poc.json").read_text())
ARMS = C["arms"]
CHOSEN = C["chosen"]
BEST = CHOSEN or min((a for a in ARMS if a + "+M3" in C["inner"]["overall"]),
                     key=lambda a: C["inner"]["overall"][a + "+M3"]["mae_s"], default=None)
STAGES = ["overall", "first third", "middle third", "last third", "last 600 s", "last 300 s"]


def f0(x):
    return "n/a" if x is None else f"{x:.0f}"


def f1(x):
    return "n/a" if x is None else f"{x:.1f}"


def sgn(x):
    return "n/a" if x is None else f"{x:+.0f}"


def models(part):
    return list(C[part]["overall"])


def headline(part):
    L = [f"| model | MAE (s) | MAPE (%) | nMAE (%) | MdAPE (%) | WAPE (%) | bias (s) | within 20% of actual (%) | skill vs elapsed |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m in models(part):
        v = C[part]["overall"][m]
        b = "**" if m in (f"{CHOSEN}+M3",) else ""
        L.append(f"| {b}{m}{b} | {f0(v['mae_s'])} | {f1(v['mape_pct'])} | {f1(v['nmae_pct'])} | {f1(v['mdape_pct'])} | "
                 f"{f1(v['wape_pct'])} | {sgn(v['bias_s'])} | {f1(v['within20pct_y_pct'])} | {v['skill_vs_elapsed']:+.3f} |")
    return "\n".join(L)


def stage_table(part, key, fmt):
    ms = models(part)
    L = ["| stage | " + " | ".join(ms) + " |", "|---" * (len(ms) + 1) + "|"]
    for st in STAGES:
        L.append(f"| {st} | " + " | ".join(fmt(C[part][st][m][key]) for m in ms) + " |")
    return "\n".join(L)


def paired_table(part):
    key = f"paired_{part}"
    if key not in C:
        return "_not computed_"
    L = ["| comparison | stage | mean MAE difference (s) | 95% tool-bootstrap CI | tools improved |", "|---|---|---|---|---|"]
    for name, d in C[key].items():
        for st, v in d.items():
            L.append(f"| {name} | {st} | {sgn(v['mean'])} | [{sgn(v['ci95'][0])}, {sgn(v['ci95'][1])}] | {v['improved']}/{v['tools']} |")
    return "\n".join(L)


def weakness_table():
    if BEST is None or "outer" not in C:
        return "_pending_"
    a, am3 = BEST, BEST + "+M3"
    sa, sb = C["side"].get("A1rw", {}), C["side"].get(a, {})
    rows = []
    for part in ("inner", "outer"):
        P = C[part]
        rows.append((f"Late optimism: bias in the last 600 s ({part})", sgn(P["last 600 s"]["A1rw+M3"]["bias_s"]),
                     sgn(P["last 600 s"][am3]["bias_s"]), f"raw: A1rw {sgn(P['last 600 s']['A1rw']['bias_s'])}, {a} {sgn(P['last 600 s'][a]['bias_s'])}"))
        rows.append((f"Early life vs elapsed: first-third MAE ({part})", f0(P["first third"]["A1rw+M3"]["mae_s"]),
                     f0(P["first third"][am3]["mae_s"]), f"elapsed {f0(P['first third']['Elapsed']['mae_s'])}; bias A1rw+M3 {sgn(P['first third']['A1rw+M3']['bias_s'])}, {am3} {sgn(P['first third'][am3]['bias_s'])}"))
    po = C["paired_outer"]
    e_ref, e_new = po.get("A1rw+M3 minus Elapsed", {}).get("overall"), po.get(f"{am3} minus Elapsed", {}).get("overall")
    if e_ref and e_new:
        rows.append(("Statistical strength: outer MAE minus elapsed, 95% CI over 10 tools",
                     f"{sgn(e_ref['mean'])} [{sgn(e_ref['ci95'][0])}, {sgn(e_ref['ci95'][1])}]",
                     f"{sgn(e_new['mean'])} [{sgn(e_new['ci95'][0])}, {sgn(e_new['ci95'][1])}]",
                     f"tools better than elapsed: {e_ref['improved']}/10 vs {e_new['improved']}/10"))
    ur = lambda s, part, name: (s.get(part, {}).get("uncertainty_rank_spearman") or {}).get(name)
    rows.append(("Uncertainty ranks errors: within-tool Spearman(width, |error|), raw intervals (outer)",
                 f"{ur(sa, 'outer', 'A1rw q05-q95 (raw)'):.2f}" if ur(sa, 'outer', 'A1rw q05-q95 (raw)') is not None else "n/a",
                 f"{ur(sb, 'outer', f'{a} q05-q95 (raw)'):.2f}" if ur(sb, 'outer', f'{a} q05-q95 (raw)') is not None else "n/a",
                 "higher = wider intervals where errors are larger"))
    hs_a, hs_b = sa.get("hmm_stage_last", {}), sb.get("hmm_stage_last", {})
    rows.append(("HMM stuck in stage 1: expected stage at last event, T6 / T7", f"{hs_a.get('T6')} / {hs_a.get('T7')}",
                 f"{hs_b.get('T6')} / {hs_b.get('T7')}", "not targeted (see wear-anchor proof of concept)"))
    ma, mb = sa.get("masking_outer_mae_s", {}), sb.get("masking_outer_mae_s", {})
    rows.append(("Images used: outer MAE with images removed minus with all modalities",
                 sgn((ma.get("no image (FT)") or 0) - (ma.get("all (FIT)") or 0)) if ma else "n/a",
                 sgn((mb.get("no image (FT)") or 0) - (mb.get("all (FIT)") or 0)) if mb else "n/a",
                 "positive = images help; A1rwC/CL carry the last photo forward"))
    oa, ob = sa.get("operational", {}).get("A1rw+M3", {}), sb.get("operational", {}).get(am3, {})
    rows.append(("Replacement policy: median lead (s) / mean discarded life (s), outer",
                 f"{f0(oa.get('median_lead_s'))} / {f0(oa.get('mean_discarded_life_s'))}",
                 f"{f0(ob.get('median_lead_s'))} / {f0(ob.get('mean_discarded_life_s'))}",
                 f"missed: {oa.get('missed')} vs {ob.get('missed')}"))
    L = [f"| weakness (A1rw+M3 vs {am3}) | A1rw+M3 | {am3} | note |", "|---|---|---|---|"]
    L += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |" for r in rows]
    return "\n".join(L)


def side_table():
    L = ["| quantity | " + " | ".join(C["side"]) + " |", "|---" * (len(C["side"]) + 1) + "|"]
    for part in ("inner", "outer"):
        for st in ("overall", "last third", "last 600 s"):
            vals = []
            for arm, s in C["side"].items():
                v = (s.get(part, {}).get("coverage_m3_mondrian") or {}).get(st)
                vals.append(f1(v))
            L.append(f"| 90% coverage, M3 + floored Mondrian conformal, {part}, {st} | " + " | ".join(vals) + " |")
    return "\n".join(L)


def poc_table():
    s = POC["summary"]
    L = ["| forecast (outer, same events) | equal-tool MAE (s) | last-third MAE (s) | tools better than elapsed |",
         "|---|---|---|---|"]
    names = {"A1rw": "A1rw", "elapsed": "elapsed life", "rel_linear": "relative-wear stage (oracle: own final wear), linear map",
             "abs_linear": "absolute-wear stage (fleet final wear), linear map", "rel_ratio": "relative wear, ratio map",
             "abs_ratio": "absolute wear, ratio map"}
    for k, n in names.items():
        L.append(f"| {n} | {f0(s[k]['equal_tool_mae_s'])} | {f0(s[k]['last_third_mae_s'])} | {s[k]['tools_better_than_elapsed']}/10 |")
    return "\n".join(L)


def main():
    src = C.get("sources", {})
    run_lines = "\n".join(f"- {a}: " + ", ".join(f"fold {k} `{r}`" for k, r in sorted(v.items())) for a, v in src.items())
    figs = sorted(p.relative_to(FINAL).as_posix() for p in FINAL.rglob("*.svg"))
    doc = f"""# Final model (IT-003): carry-forward fusion vs A1rw, raw and with the M3 RUL-clock filter

Generated by `rca_analysis/final_compare.py` and `rca_analysis/final_writeup.py`. Every per-arm metric comes from the same
code as the A1rw evaluation (`a1rw_posthoc.py`, `a1rw_report.py`; full per-arm results in `docs/final/<arm>/metrics.json`,
`posthoc.json` and `fig/`). Equal-tool aggregation, Nonastreda; inner = out-of-fold over 40 fit-tool units (each tool in
4 folds), outer = 10 unseen tools (one per refit). MAPE excludes no events here (actual RUL > 0 at every scored event).

## 0. Result

Selection rule (fixed before any outer number was read): {C['rule']}
Candidate set declared in the RCA ledger before any A1rwCL result was read: A1rwC+M3, A1rwCL+M3, ENS(A1rw,A1rwC)+M3,
ENS(A1rw,A1rwCL)+M3, ENS(A1rw,A1rwC,A1rwCL)+M3. With five candidates the winner's inner margin is optimistically biased.

**Decision: {C['choice_reason']}.**

### Inner (out-of-fold; the selection data)

{headline('inner')}

### Outer (10 unseen tools; reported, never used to select)

{headline('outer') if 'outer' in C else '_pending_'}

## 1. What was changed, what was tried and rejected, what was left out

- **A1rwC** = A1rw + carry-forward fusion: the latest delivered embedding of each modality (photos arrive only at tool
  inspections, never at forecast events) is carried forward, so the fusion weighs it with the current force and text and
  the F1 cross-modal interaction fires whenever at least two modalities have been delivered (causal: only past
  deliveries). Code: `wp05/fusion.py` (`Fusion.carry`), arm option `carry_forward`.
- **A1rwCL** = A1rwC + light training terms in the integrated objective (`wp06/model.py: extra_terms`):
  clock consistency 0.02 x Huber(yhat_t - yhat_(t-1) + dtau) between consecutive labelled events, and late
  overestimation 0.03 x Huber(max(0, yhat - y)) for y <= 600 s.
- **ENS:A+B[+C]** = equal-weight average of the members' raw forecasts (mean, median, interval bounds) on identical
  events, then the same M3 filter and conformal intervals (nested inner LOTO). Motivation: A1rwC is better than A1rw in
  mid-life and worse late (inner, raw: middle third -72 s, last 600 s +158 s), so their errors partly cancel.
  For ENS arms, HMM internals in the side tables describe the first member (A1rw).
- **Rejected (IT-002):** the same two terms at 0.2 / 0.3 (arms A1rwT, A1rwTC). Fusion and HMM phases reproduced A1rw
  exactly, but in the expert phase the validation-tool MAE was worse on 3/3 fold-0 fits at epoch 11 (970 vs 901,
  961 vs 847, 1028 vs 976 s; one fit early-stopped at epoch 6 with best 1028 vs A1rw's 890). The terms were ~6x the
  existing point-error term and rewarded forecasts that ignore new evidence. Runs cancelled to save GPU time.
- **Already in place:** the neural head is lognormal (it is trained on log RUL); "log-RUL loss" needs no change.
- **Left out: HMM stages anchored to wear.** Stuck stages occur only in fold 3 (T6, T7: expected stage at the last
  event 1.01) with average error; the worst tools (T5, T10) progress normally. End-of-life wear spans 124-334 um, so no
  wear threshold defines a stage. Labels-only proof of concept (`rca_analysis/hmm_wear_poc.py`): even perfectly measured
  wear progress forecasts RUL worse than the clock:

{poc_table()}

  Relative wear tracks life fraction (mean r = {POC['relwear_vs_lifefrac_corr_mean']:.2f}) but lags it
  (mean |difference| {POC['relwear_minus_lifefrac_mean_abs']:.2f}). Kept as backlog S-008.

## 2. The weaknesses of A1rw+M3, before and after

{weakness_table()}

## 3. MAE by life stage (s)

### Inner
{stage_table('inner', 'mae_s', f0)}

### Outer
{stage_table('outer', 'mae_s', f0) if 'outer' in C else '_pending_'}

## 4. Signed bias by life stage (s; positive = forecast too long = optimistic)

### Inner
{stage_table('inner', 'bias_s', sgn)}

### Outer
{stage_table('outer', 'bias_s', sgn) if 'outer' in C else '_pending_'}

## 5. MAPE by life stage (%)

### Inner
{stage_table('inner', 'mape_pct', f1)}

### Outer
{stage_table('outer', 'mape_pct', f1) if 'outer' in C else '_pending_'}

## 6. Paired tool-level tests (MAE difference, negative = first model better; 10 000 tool bootstrap resamples)

### Inner
{paired_table('inner')}

### Outer
{paired_table('outer')}

## 7. Intervals

{side_table()}

## 8. Figures

""" + "\n".join(f"- [{f}]({f})" for f in figs) + f"""

## 9. Protocol, runs and exposure

{run_lines}

- Each arm: 5 outer folds x (4 inner fits + 1 refit), seed 0, single-element proxy runs (refits trained after their own
  inner fits, refit epochs = median inner best epochs), same frozen encoders and caches as the baseline
  (`IT-000-full-62330da-1208-074802`), A100 GPUs, bad nodes ruche-gpu13/16 excluded.
- Post hoc exactly as for A1rw: M3 gain per fold chosen by nested inner leave-one-tool-out, conformal scales fitted on
  inner only.
- Outer-test exposure: read once, after the inner selection was recorded, at the owner's explicit request; counted as a
  test peek in DECISIONS.md and the RCA ledger. Proxy runs cannot open a ledger milestone (full runs only).
- Caveats: 10 outer tools and one seed; differences inside the bootstrap CIs are not statistically established.
"""
    (FINAL / "FINAL_MODEL.md").write_text(doc)
    print("wrote", FINAL / "FINAL_MODEL.md")


if __name__ == "__main__":
    main()
