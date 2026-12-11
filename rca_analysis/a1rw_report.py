"""Full evaluation of the baseline A1rw (raw and post-hoc M3) against the matched elapsed-life baseline.

Inner = out-of-fold forecasts of the 4 inner fits of each outer fold (every tool appears in 4 outer folds' inner OOF);
outer = the refit of each outer fold on its 2 outer-test tools (10 tools, each predicted once).
Aggregation: metrics are computed per fit-tool unit, averaged over the units of a tool, then over tools
(equal-tool). Error quantiles use an equal-tool weighted event distribution (each tool total weight 1/n_tools)
and are also given pooled. T_u (true lifetime = y + tau at every event) is used retrospectively for evaluation only.
Writes docs/a1rw/metrics.json, docs/a1rw/fig/*.svg and docs/a1rw/A1RW_EVALUATION.md.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rca_analysis.a1rw_data import ART, FOLDS, NATURAL, SOURCES, fit_meta, load  # noqa: E402
from rca_analysis.svgplot import bar_chart, line_chart  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / os.environ.get("REPORT_OUT", "docs/a1rw")
FIG = OUT / "fig"
ARM = os.environ.get("REPORT_ARM", "A1rw")
AM3 = ARM + "+M3"
RAWI = f"{ARM} q05-q95 (raw)"
CONFI = f"{ARM} conformal (inner-fitted)"
M3CONF = f"{AM3} conformal (inner-fitted)"
M3MOND = f"{AM3} Mondrian conformal, floored (inner-fitted)"
M3 = "M3 constant-gain RUL-clock filter"
STAGES = ("overall", "first third", "middle third", "last third", "last 600 s", "last 300 s")
MODELS = (ARM, AM3, "Elapsed")
MASKS = {"all (FIT)": "feed/subset/FIT", "no image (FT)": "feed/subset/FT", "no text (FI)": "feed/subset/FI",
         "no force (IT)": "feed/subset/IT", "force only": "feed/subset/F", "image only": "feed/subset/I",
         "text only": "feed/subset/T", "nothing": "feed/empty"}
rng = np.random.default_rng(0)


# ------------------------------------------------------------------------------------------------ data
def units(part):
    raw = load(ARM, part, views=None)
    ph = json.loads((OUT / "posthoc_forecasts.json").read_text())
    out = []
    for k in FOLDS:
        for u, views in raw[k].items():
            a = views[NATURAL]
            T = float(np.median(a["y"] + a["tau_s"]))
            c = ph[M3][part][f"{k}|{u}"]
            c0 = ph["M0 raw"][part][f"{k}|{u}"]
            out.append(dict(
                fold=k, tool=u, y=a["y"], tau=a["tau_s"], T=T, frac=a["tau_s"] / T, life_fit=a["life_fit"],
                views=views, realized=a["realized"],
                pred={ARM: a["mean"], AM3: np.asarray(c["x"]), "Elapsed": a["elapsed"]},
                passage=a["passage"], q={"lo": a["lo"], "median": a["median"], "hi": a["hi"]},
                intervals={RAWI: (a["lo"], a["hi"]),
                           CONFI: (np.asarray(c0["lo_cal"]), np.asarray(c0["hi_cal"])),
                           M3CONF: (np.asarray(c["lo_cal"]), np.asarray(c["hi_cal"]))},
                m3_band=(np.asarray(c["lo"]), np.asarray(c["hi"]))))
    return out


BINS = (0.0, 600.0, 1500.0, np.inf)  # bands of the PREDICTED RUL (causal; never the true RUL)


def mondrian(us_in, us_out, target=0.90):
    """Floored Mondrian (band-conditional) conformal scale for the M3 interval: per outer fold k and per predicted-RUL band,
    the smallest s with coverage >= 90% on fold k's inner LOTO-corrected forecasts (equal unit weight), applied to the
    outer test. Calibration (inner) and assessment (outer) data are disjoint."""
    scales = {}
    floor = {int(k): v for k, v in json.loads((OUT / "posthoc.json").read_text())["methods"][M3]
             ["interval_scale_by_fold"].items()}
    for k in FOLDS:
        inn = [un for un in us_in if un["fold"] == k]
        for b in range(len(BINS) - 1):
            best = 6.0
            for sc in np.round(np.arange(0.3, 6.001, 0.02), 2):
                covs = []
                for un in inn:
                    x = un["pred"][AM3]
                    m = (x >= BINS[b]) & (x < BINS[b + 1])
                    if m.any():
                        lo, hi = un["m3_band"]
                        covs.append(np.mean((un["y"][m] >= x[m] - sc * (x[m] - lo[m])) &
                                            (un["y"][m] <= x[m] + sc * (hi[m] - x[m]))))
                if covs and np.mean(covs) >= target:
                    best = float(sc)
                    break
            scales[(k, b)] = max(best, floor[k])  # never narrower than the fold's global conformal scale
    for un in us_in + us_out:
        x = un["pred"][AM3]
        lo, hi = un["m3_band"]
        sc = np.array([scales[(un["fold"], int(np.searchsorted(BINS, v, side="right") - 1))] for v in x])
        un["intervals"][M3MOND] = (x - sc * (x - lo), x + sc * (hi - x))
    return {f"fold{k}|band{b}": v for (k, b), v in scales.items()}


def stage_mask(un, st):
    y, f = un["y"], un["frac"]
    return {"overall": np.ones_like(y, bool), "first third": f < 1 / 3, "middle third": (f >= 1 / 3) & (f < 2 / 3),
            "last third": (f >= 2 / 3) & (f < 1), "last 600 s": (y > 0) & (y <= 600),
            "last 300 s": (y > 0) & (y <= 300)}[st]


# ------------------------------------------------------------------------------------------------ metrics
def point_metrics(y, x, T, el):
    e = x - y
    pos = y > 0
    ep = e[e > 0]
    return dict(
        n=int(len(y)), mae_s=float(np.mean(abs(e))), bias_s=float(np.mean(e)),
        nmae_pct=float(100 * np.mean(abs(e) / T)), nbias_pct=float(100 * np.mean(e / T)),
        mape_pct=float(100 * np.mean(abs(e[pos]) / y[pos])) if pos.any() else None, mape_excluded=int((~pos).sum()),
        mpe_pct=float(100 * np.mean(e[pos] / y[pos])) if pos.any() else None,
        mdape_pct=float(100 * np.median(abs(e[pos]) / y[pos])) if pos.any() else None,
        within20pct_y_pct=float(100 * np.mean(abs(e[pos]) <= 0.2 * y[pos])) if pos.any() else None,
        wape_pct=float(100 * np.sum(abs(e)) / np.sum(y)) if np.sum(y) > 0 else None,
        mse_s2=float(np.mean(e ** 2)),
        pos_err_mean_s=float(np.mean(ep)) if len(ep) else None,
        pos_err_p50_s=float(np.median(ep)) if len(ep) else None,
        pos_err_p90_s=float(np.quantile(ep, 0.9)) if len(ep) else None,
        over_pct=float(100 * np.mean(e > 0)), under_pct=float(100 * np.mean(e < 0)),
        within300_pct=float(100 * np.mean(abs(e) <= 300)), within10life_pct=float(100 * np.mean(abs(e) <= 0.1 * T)),
        over300_pct=float(100 * np.mean(e > 300)), under300_pct=float(100 * np.mean(e < -300)),
        mean_actual_s=float(np.mean(y)), mean_pred_s=float(np.mean(x)),
        elapsed_mae_s=float(np.mean(abs(el - y))))


def interval_metrics(y, lo, hi, T, alpha=0.10):
    return dict(coverage_pct=float(100 * np.mean((y >= lo) & (y <= hi))), width_s=float(np.mean(hi - lo)),
                nwidth_pct=float(100 * np.mean((hi - lo) / T)), lower_miss_pct=float(100 * np.mean(y < lo)),
                upper_miss_pct=float(100 * np.mean(y > hi)),
                interval_score_s=float(np.mean((hi - lo) + 2 / alpha * np.maximum(lo - y, 0)
                                               + 2 / alpha * np.maximum(y - hi, 0))))


def quantile_metrics(y, q):
    out = {}
    for p, key in ((0.05, "lo"), (0.5, "median"), (0.95, "hi")):
        out[f"obs_le_q{int(p * 100):02d}_pct"] = float(100 * np.mean(y <= q[key]))
        out[f"pinball_q{int(p * 100):02d}_s"] = float(np.mean((p - (y < q[key])) * (y - q[key])))
    # WIS with one central 90% interval and the median (K = 1)
    is90 = (q["hi"] - q["lo"]) + 20 * np.maximum(q["lo"] - y, 0) + 20 * np.maximum(y - q["hi"], 0)
    out["wis_s"] = float(np.mean((0.5 * abs(y - q["median"]) + 0.05 * is90) / 1.5))
    return out


def aggregate(per_unit, us):
    """Equal-tool mean of unit metrics: average units of a tool, then tools. RMSE from per-tool MSE."""
    by_tool = {}
    for m, un in zip(per_unit, us):
        if m is not None:
            by_tool.setdefault(un["tool"], []).append(m)
    out = {"tools": len(by_tool), "units": sum(len(v) for v in by_tool.values()),
           "events": int(sum(m.get("n", 0) for v in by_tool.values() for m in v))}
    keys = next(iter(by_tool.values()))[0].keys()
    for key in keys:
        if key == "n":
            continue
        tool_vals = []
        for v in by_tool.values():
            xs = [m[key] for m in v if m.get(key) is not None]
            if xs:
                tool_vals.append(np.mean(xs))
        out[key] = float(np.mean(tool_vals)) if tool_vals else None
    if "mse_s2" in out and out["mse_s2"] is not None:
        out["rmse_s"] = float(np.sqrt(out["mse_s2"]))
    if out.get("elapsed_mae_s"):
        out["skill_vs_elapsed"] = 1 - out["mae_s"] / out["elapsed_mae_s"]
    return out


def tool_level(per_unit, us, key):
    by = {}
    for m, un in zip(per_unit, us):
        if m is not None and m.get(key) is not None:
            by.setdefault(un["tool"], []).append(m[key])
    return {u: float(np.mean(v)) for u, v in by.items()}


def abs_err_quantiles(us, model, st):
    errs, w = [], []
    tools = {}
    for un in us:
        msk = stage_mask(un, st)
        if msk.any():
            tools.setdefault(un["tool"], []).append(abs(un["pred"][model][msk] - un["y"][msk]))
    for u, lst in tools.items():
        for e in lst:
            errs.append(e)
            w.append(np.full(len(e), 1 / (len(e) * len(lst) * len(tools))))
    e, w = np.concatenate(errs), np.concatenate(w)
    o = np.argsort(e)
    cw = np.cumsum(w[o]) / w.sum()
    eq = {f"p{p}": float(e[o][np.searchsorted(cw, p / 100)]) for p in (50, 90, 95)}
    pooled = {f"p{p}": float(np.quantile(e, p / 100)) for p in (50, 90, 95)}
    return dict(equal_tool=eq, pooled=pooled)


def cluster_boot(tool_diff, n=10000):
    """Tool-level paired differences; resample tools (a tool's events stay together inside its value)."""
    d = np.array(list(tool_diff.values()))
    idx = rng.integers(0, len(d), (n, len(d)))
    lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
    srt = np.sort(d)
    total = d.sum()
    top2 = float(srt[:2].sum() / total) if total < 0 else None
    return dict(mean=float(d.mean()), ci95=[float(lo), float(hi)], improved=int((d < 0).sum()), tools=len(d),
                share_of_gain_from_best_2_tools=top2)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else None


# ------------------------------------------------------------------------------------------------ analyses
def evaluate(us):
    res = {"point": {}, "quantiles_abs_error": {}, "intervals": {}, "quantile_calibration": {}, "per_tool": {},
           "subset_counts": {}}
    for st in STAGES:
        res["point"][st] = {}
        res["quantiles_abs_error"][st] = {}
        ok = [stage_mask(un, st).sum() >= (2 if st == "last 300 s" else 1) for un in us]
        res["subset_counts"][st] = dict(tools=len({un["tool"] for un, o in zip(us, ok) if o}),
                                        units=int(sum(ok)),
                                        events=int(sum(stage_mask(un, st).sum() for un, o in zip(us, ok) if o)),
                                        tools_missing=sorted({un["tool"] for un in us} -
                                                             {un["tool"] for un, o in zip(us, ok) if o}))
        for model in MODELS:
            pu = []
            for un, o in zip(us, ok):
                msk = stage_mask(un, st)
                pu.append(point_metrics(un["y"][msk], un["pred"][model][msk], un["T"],
                                        un["pred"]["Elapsed"][msk]) if o else None)
            res["point"][st][model] = aggregate(pu, us)
            res["quantiles_abs_error"][st][model] = abs_err_quantiles([u for u, o in zip(us, ok) if o], model, st)
            if st == "overall":
                res["per_tool"][model] = {key: tool_level(pu, us, key) for key in
                                          ("mae_s", "bias_s", "nmae_pct", "nbias_pct", "mape_pct", "mpe_pct",
                                           "mdape_pct", "wape_pct", "over_pct", "within300_pct", "within10life_pct",
                                           "within20pct_y_pct", "mse_s2", "elapsed_mae_s")}
        res["intervals"][st] = {}
        for iname in us[0]["intervals"]:
            pu = []
            for un, o in zip(us, ok):
                msk = stage_mask(un, st)
                lo, hi = un["intervals"][iname]
                pu.append(interval_metrics(un["y"][msk], lo[msk], hi[msk], un["T"]) if o else None)
            agg = aggregate(pu, us)
            cov_tool = tool_level(pu, us, "coverage_pct")
            agg["worst_tool_coverage_pct"] = min(cov_tool.values())
            agg["worst_tool"] = min(cov_tool, key=cov_tool.get)
            res["intervals"][st][iname] = agg
            if st == "overall":
                res.setdefault("per_tool_intervals", {})[iname] = {
                    key: tool_level(pu, us, key) for key in ("coverage_pct", "width_s", "nwidth_pct",
                                                             "lower_miss_pct", "upper_miss_pct", "interval_score_s")}
        pu = [quantile_metrics(un["y"][stage_mask(un, st)], {k: v[stage_mask(un, st)] for k, v in un["q"].items()})
              if o else None for un, o in zip(us, ok)]
        res["quantile_calibration"][st] = aggregate(pu, us)
    # modality availability by life stage (natural feed view, events where the modality was delivered)
    avail = {}
    for st in ("first third", "middle third", "last third", "last 600 s"):
        rows = {mod: [] for mod in "FIT"}
        for un in us:
            msk = stage_mask(un, st)
            r = [x for x, o in zip(un["realized"], msk) if o]
            if r:
                for mod in "FIT":
                    rows[mod].append(np.mean([mod in x for x in r]))
        avail[st] = {mod: float(100 * np.mean(v)) for mod, v in rows.items()}
    res["fresh_share_by_stage_pct"] = avail
    # gaps
    res["sampling"] = {un["tool"]: dict(events=int(len(un["y"])), T_s=un["T"],
                                        median_gap_s=float(np.median(np.diff(un["tau"]))),
                                        max_gap_s=float(np.max(np.diff(un["tau"]))),
                                        min_y_s=float(un["y"].min()), first_frac=float(un["frac"][0]))
                       for un in us}
    yall = np.concatenate([un["y"] for un in us])
    res["actual_rul_distribution_s"] = {f"p{p}": float(np.quantile(yall, p / 100)) for p in (0, 5, 25, 50, 75, 95, 100)}
    res["actual_rul_zero_or_negative"] = int((yall <= 0).sum())
    res["actual_rul_below_60s"] = int((yall < 60).sum())
    # paired differences (cluster bootstrap over tools)
    res["paired"] = {}
    for a_name, b_name in ((ARM, "Elapsed"), (AM3, "Elapsed"), (AM3, ARM)):
        rec = {}
        for st, key in (("overall", "mae_s"), ("last third", "mae_s"), ("last 600 s", "mae_s"), ("overall", "nmae_pct"),
                        ("overall", "within300_pct"), ("overall", "within10life_pct"), ("overall", "over_pct"),
                        ("last third", "within300_pct"), ("last 600 s", "over_pct")):
            ta, tb = {}, {}
            for model, store in ((a_name, ta), (b_name, tb)):
                pu = []
                for un in us:
                    msk = stage_mask(un, st)
                    pu.append(point_metrics(un["y"][msk], un["pred"][model][msk], un["T"], un["pred"]["Elapsed"][msk])
                              if msk.any() else None)
                store.update(tool_level(pu, us, key))
            diff = {u: ta[u] - tb[u] for u in ta if u in tb}
            if key in ("within300_pct", "within10life_pct"):
                diff = {u: -v for u, v in diff.items()}  # negative = better for every row
            rec[f"{st} | {key}"] = cluster_boot(diff)
        res["paired"][f"{a_name} minus {b_name}"] = rec
    # fold variation
    res["by_fold"] = {}
    for k in FOLDS:
        fu = [un for un in us if un["fold"] == k]
        res["by_fold"][k] = {model: float(np.mean([np.mean(abs(un["pred"][model] - un["y"])) for un in fu]))
                             for model in MODELS}
    # uncertainty vs error
    res["uncertainty_vs_error"] = {}
    for iname in (RAWI, M3CONF, M3MOND):
        model = ARM if iname == RAWI else AM3
        rho = {}
        for un in us:
            lo, hi = un["intervals"][iname]
            rho.setdefault(un["tool"], []).append(spearman(hi - lo, abs(un["pred"][model] - un["y"])))
        rel, err, w = [], [], []
        tools = {un["tool"] for un in us}
        cnt = {u: sum(1 for x in us if x["tool"] == u) for u in tools}
        for un in us:
            lo, hi = un["intervals"][iname]
            rel.append((hi - lo) / np.maximum(un["pred"][model], 1.0))
            err.append(abs(un["pred"][model] - un["y"]))
            w.append(np.full(len(un["y"]), 1 / (len(un["y"]) * cnt[un["tool"]])))
        rel, err, w = map(np.concatenate, (rel, err, w))
        o = np.argsort(rel)
        rc = []
        for keep in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
            sel = o[: int(round(keep * len(o)))]
            rc.append(dict(retained_pct=100 * keep, rejected_pct=100 * (1 - keep),
                           mae_s=float(np.sum(err[sel] * w[sel]) / np.sum(w[sel]))))
        res["uncertainty_vs_error"][iname] = dict(
            within_tool_spearman_width_abs_error=float(np.mean([np.mean(v) for v in rho.values()])),
            risk_coverage_by_relative_width=rc)
    return res


def masking(us):
    """Inference-time causal masking from the saved outage views (same fitted model, no retraining)."""
    out = {}
    for label, v in MASKS.items():
        pu, d_abs, per_stage = [], [], {}
        for un in us:
            a = un["views"].get(v)
            if a is None:
                continue
            base = un["views"]["feed/subset/FIT"]
            m = point_metrics(a["y"], a["mean"], un["T"], a["elapsed"])
            m.update(interval_metrics(a["y"], a["lo"], a["hi"], un["T"]))
            f = a["tau_s"] / un["T"]
            late = f >= 2 / 3
            m["late_mae_s"] = float(np.mean(abs(a["mean"][late] - a["y"][late]))) if late.any() else None
            m["mean_abs_shift_vs_all_s"] = float(np.mean(abs(a["mean"] - base["mean"])))
            for st, mk in (("first third", f < 1 / 3), ("middle third", (f >= 1 / 3) & (f < 2 / 3)), ("last third", late)):
                if mk.any():
                    per_stage.setdefault(st, []).append(float(np.mean(abs(a["mean"][mk] - base["mean"][mk]))))
            pu.append(m)
        uu = [un for un in us if v in un["views"]]
        if not pu:
            continue
        agg = aggregate(pu, uu)
        agg["shift_by_stage_s"] = {k: float(np.mean(x)) for k, x in per_stage.items()}
        agg["per_tool_mae_s"] = tool_level(pu, uu, "mae_s")
        if label != "all (FIT)" and "all (FIT)" in out:
            ref = out["all (FIT)"]["per_tool_mae_s"]
            agg["tools_worse_than_all"] = int(sum(agg["per_tool_mae_s"][u] > ref[u] for u in ref))
        out[label] = agg
    return out


def operational(us_in, us_out, model):
    """Replace at the first event with predicted RUL <= h. h per outer fold from its inner OOF forecasts:
    smallest h with at most 10% of inner units missed; missed = no warning while y >= 60 s."""
    def outcome(un, h):
        x, y = un["pred"][model], un["y"]
        hit = np.nonzero(x <= h)[0]
        if not len(hit) or y[hit[0]] < 60:
            return dict(missed=True, lead_s=float(y[hit[0]]) if len(hit) else 0.0)
        return dict(missed=False, lead_s=float(y[hit[0]]), premature=bool(y[hit[0]] > 900))
    res = {}
    for k in FOLDS:
        inn = [un for un in us_in if un["fold"] == k]
        h_sel = None
        for h in range(0, 3001, 25):
            miss = np.mean([outcome(un, h)["missed"] for un in inn])
            if miss <= 0.10:
                h_sel = h
                break
        h_sel = 3000 if h_sel is None else h_sel
        for un in (x for x in us_out if x["fold"] == k):
            o = outcome(un, h_sel)
            o["h_s"] = h_sel
            x, y = un["pred"][model], un["y"]
            warn, true = x <= h_sel, y <= 300
            o["pass_precision"] = float((warn & true).sum() / max(warn.sum(), 1))
            o["pass_recall"] = float((warn & true).sum() / max(true.sum(), 1)) if true.any() else None
            o["pass_fpr"] = float((warn & ~true).sum() / max((~true).sum(), 1))
            res[un["tool"]] = o
    ok = [o for o in res.values() if not o["missed"]]
    summ = dict(tools=len(res), missed=sum(o["missed"] for o in res.values()),
                premature=sum(o.get("premature", False) for o in res.values()),
                median_lead_s=float(np.median([o["lead_s"] for o in ok])) if ok else None,
                mean_discarded_life_s=float(np.mean([o["lead_s"] for o in ok])) if ok else None,
                pass_precision=float(np.mean([o["pass_precision"] for o in res.values()])),
                pass_recall=float(np.mean([o["pass_recall"] for o in res.values() if o["pass_recall"] is not None])),
                pass_fpr=float(np.mean([o["pass_fpr"] for o in res.values()])))
    return dict(summary=summ, per_tool=res)


def inspection():
    """Inspection-informed forecasters (measured wear / wear sensor), reported separately: point = median,
    interval = q10..q90 (nominal 80%). Only the baseline run has inspection jobs (A1rw); other arms report none."""
    out = {}
    if ARM != "A1rw" or ARM in SOURCES:  # inspection jobs exist only in the v7 baseline run
        return out
    for mode in ("measured", "sensor"):
        for part, roles in (("inner", [f"inner{r}" for r in range(4)]), ("outer", ["refit"])):
            per = {}
            for k in FOLDS:
                for role in roles:
                    f = ART / f"inspection/{mode}/nonastreda/fold{k}/{role}.json"
                    if not f.exists():
                        continue
                    r = json.loads(f.read_text())
                    for u, p in r["predictions"].items():
                        y = np.asarray(p["y"], float)
                        ok = np.isfinite(y)
                        y, tau = y[ok], np.asarray(p["tau_s"], float)[ok]
                        med, lo, hi = (np.asarray(p[key], float)[ok] for key in ("median", "lo", "hi"))
                        T = float(np.median(y + tau))
                        el = np.maximum(0, r["life_s"] - tau)
                        m = point_metrics(y, med, T, el)
                        m.update(interval_metrics(y, lo, hi, T, alpha=0.20))
                        per.setdefault(u, []).append(m)
            if per:
                tools = list(per)
                agg = {key: float(np.mean([np.mean([m[key] for m in per[u] if m.get(key) is not None]) for u in tools]))
                       for key in ("mae_s", "nmae_pct", "mape_pct", "wape_pct", "bias_s", "over_pct", "coverage_pct",
                                   "width_s", "elapsed_mae_s")}
                agg["skill_vs_elapsed"] = 1 - agg["mae_s"] / agg["elapsed_mae_s"]
                agg["tools"] = len(tools)
                out[f"{mode} | {part}"] = agg
    return out


def model_internals():
    out = {"hmm": {}, "fusion": {}, "learning": {}, "nll_outer": {}, "warning_outer": {}}
    # v8 arms (fit sources set): proxy runs have no scored outer file; NLL/warning outer are not reported for them
    test = {} if ARM in SOURCES else json.loads((ART / "score/test.json").read_text())["datasets"]["nonastreda"]
    for u, d in (test.get("per_seed", {}).get(ARM, {}).get("0", {}) if test else {}).items():
        out["nll_outer"][u] = d.get("nll")
        out["warning_outer"][u] = dict(ctmc=d.get("warning_ctmc"), neural=d.get("warning_neural"))
    for k in FOLDS:
        r = fit_meta(k, ARM)
        for u, h in r["diagnostics"]["hmm"].items():
            out["hmm"][u] = dict(h, fold=k)
        out["fusion"][k] = r["diagnostics"]["fusion"]
        out["learning"][k] = {ph: dict(best_epoch=v["best_epoch"], epochs_run=v["epochs_run"], curve=v["curve"])
                              for ph, v in r["history"].items()}
        out.setdefault("training_scope", {})[k] = dict(fit_scope=r["fit_scope"], life_s=r["life_s"],
                                                       query_scope=r["query_scope"])
    return out


# ------------------------------------------------------------------------------------------------ figures
def figures(res, us_out, us_in, mask_out, ph):
    FIG.mkdir(parents=True, exist_ok=True)
    for un in us_out:
        lo, hi = un["intervals"][M3MOND]
        line_chart(FIG / f"rul_{un['tool']}.svg",
                   [dict(name="actual RUL", x=un["tau"], y=un["y"], color="#111827"),
                    dict(name=ARM, x=un["tau"], y=un["pred"][ARM], color="#dc2626"),
                    dict(name=AM3, x=un["tau"], y=un["pred"][AM3], color="#2563eb"),
                    dict(name="elapsed-life baseline", x=un["tau"], y=un["pred"]["Elapsed"], color="#6b7280",
                         dash=True)],
                   bands=[dict(x=un["tau"], lo=lo, hi=hi)],
                   title=f"Outer-test tool {un['tool']} (fold {un['fold']}): actual vs predicted RUL",
                   xlabel="elapsed cutting time tau (s)", ylabel="RUL (s)", w=560, h=330)
    for part, us in (("outer", us_out), ("inner", us_in)):
        ser = []
        for model, color in ((ARM, "#dc2626"), (AM3, "#2563eb")):
            xs = np.concatenate([un["frac"] for un in us])
            es = np.concatenate([un["pred"][model] - un["y"] for un in us])
            o = np.argsort(xs)
            ser.append(dict(name=model, x=xs[o], y=es[o], color=color, marker=True, marker_only=True))
        line_chart(FIG / f"signed_error_vs_life_{part}.svg", ser, hlines=((0, "zero error"), (300, "+300 s"),
                                                                          (-300, "-300 s")),
                   title=f"Signed error vs elapsed life fraction ({part})", xlabel="tau / T_u (evaluation only)",
                   ylabel="predicted - actual RUL (s)")
        p = res[part]["point"]
        st3 = ["first third", "middle third", "last third", "last 600 s"]
        bar_chart(FIG / f"nmae_by_stage_{part}.svg", st3,
                  [(m, [p[s][m]["nmae_pct"] for s in st3]) for m in MODELS],
                  title=f"Lifetime-normalised MAE by stage ({part}, equal-tool)", ylabel="100 mean(|e|/T_u) (%)")
        bar_chart(FIG / f"tolerance_{part}.svg",
                  ["late: within 300 s", "late: within 10% T", "last 600: within 300 s", "last 600: e > +300 s"],
                  [(m, [p["last third"][m]["within300_pct"], p["last third"][m]["within10life_pct"],
                        p["last 600 s"][m]["within300_pct"], p["last 600 s"][m]["over300_pct"]]) for m in MODELS],
                  title=f"Late-life tolerance rates ({part}, equal-tool, descriptive)", ylabel="% of events")
        tools = sorted(res[part]["per_tool"][ARM]["mae_s"], key=lambda t: int(t[1:]))
        bar_chart(FIG / f"per_tool_vs_elapsed_{part}.svg", tools,
                  [(m, [res[part]["per_tool"][m]["mae_s"][t] - res[part]["per_tool"]["Elapsed"]["mae_s"][t]
                        for t in tools]) for m in (ARM, AM3)],
                  title=f"Per-tool MAE minus elapsed-baseline MAE ({part}; negative = better)", ylabel="s")
        st = ["first third", "middle third", "last third", "last 600 s"]
        iv = res[part]["intervals"]
        bar_chart(FIG / f"coverage_by_stage_{part}.svg", st,
                  [(n, [iv[s][n]["coverage_pct"] for s in st]) for n in iv["overall"]],
                  hlines=((90, "nominal 90%"),), title=f"90% interval coverage by stage ({part})", ylabel="%")
        qc = res[part]["quantile_calibration"]["overall"]
        line_chart(FIG / f"quantile_calibration_{part}.svg",
                   [dict(name="ideal", x=[0, 100], y=[0, 100], color="#6b7280", dash=True),
                    dict(name=f"{ARM} predictive quantiles", x=[5, 50, 95],
                         y=[qc["obs_le_q05_pct"], qc["obs_le_q50_pct"], qc["obs_le_q95_pct"]], marker=True)],
                   title=f"Quantile calibration, raw {ARM} ({part})", xlabel="nominal p (%)",
                   ylabel="observed % y <= q_p", w=420, h=380)
        rc = res[part]["uncertainty_vs_error"]
        line_chart(FIG / f"risk_coverage_{part}.svg",
                   [dict(name=n, x=[r["retained_pct"] for r in v["risk_coverage_by_relative_width"]],
                         y=[r["mae_s"] for r in v["risk_coverage_by_relative_width"]], marker=True)
                    for n, v in rc.items()],
                   title=f"Risk-coverage: keep the most certain forecasts ({part})",
                   xlabel="retained forecasts (%)", ylabel="MAE of retained (s)")
    xs, ys = [], []
    for un in us_out:
        lo, hi = un["intervals"][RAWI]
        xs.append(hi - lo)
        ys.append(abs(un["pred"][ARM] - un["y"]))
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    o = np.argsort(xs)
    line_chart(FIG / "error_vs_uncertainty_outer.svg",
               [dict(name=f"raw {ARM} events", x=xs[o], y=ys[o], marker=True, marker_only=True)],
               title=f"Absolute error vs 90% interval width (raw {ARM}, outer)", xlabel="interval width (s)",
               ylabel="|error| (s)")
    labels = list(mask_out)
    bar_chart(FIG / "masking_outer.svg", labels,
              [("MAE", [mask_out[k]["mae_s"] for k in labels]), ("last-third MAE", [mask_out[k]["late_mae_s"] for k in labels])],
              title=f"Inference-time modality masking, {ARM} outer test (same model)", ylabel="s", rotate=True)
    s = ph["alpha_sensitivity"]["M3"]
    line_chart(FIG / "alpha_sensitivity.svg",
               [dict(name="inner OOF (all tools)", x=s["alpha"], y=s["inner_mae_s"]),
                dict(name="outer test", x=s["alpha"], y=s["outer_mae_s"])],
               hlines=((s["outer_mae_s"][-1], f"raw {ARM} outer {s['outer_mae_s'][-1]:.0f} s"),
                       (s["inner_mae_s"][-1], f"raw {ARM} inner {s['inner_mae_s'][-1]:.0f} s")),
               title=f"M3 filter: MAE vs a single global gain alpha (alpha = 1 is raw {ARM})",
               xlabel="gain alpha", ylabel="equal-tool MAE (s)")
    names = list(ph["methods"])
    bar_chart(FIG / "posthoc_methods.svg", [n.split(" ")[0] for n in names],
              [("inner LOTO (selection)", [ph["methods"][n]["inner_loto_mae_s"] for n in names]),
               ("outer test (confirmation)", [ph["methods"][n]["outer_mae_s"] for n in names])],
              hlines=((719, "outer elapsed baseline 719 s"),),
              title=f"Post-hoc corrections of {ARM}: equal-tool MAE", ylabel="s")
    learn = res["internals"]["learning"]
    ser = [dict(name=f"fold {k}", x=list(range(1, len(v["joint"]["curve"]) + 1)), y=v["joint"]["curve"])
           for k, v in learn.items()]
    line_chart(FIG / "learning_joint.svg", ser, title=f"{ARM} refits: joint-phase training loss per epoch",
               xlabel="epoch", ylabel="training loss")
    # case studies: masking trajectories
    for un in us_out:
        if un["tool"] not in res["cases"]:
            continue
        ser = [dict(name="actual", x=un["tau"], y=un["y"], color="#111827")]
        for label, v, color in (("all modalities", "feed/subset/FIT", "#dc2626"), ("no image", "feed/subset/FT", "#16a34a"),
                                ("no text", "feed/subset/FI", "#9333ea"), ("no force", "feed/subset/IT", "#ea580c")):
            a = un["views"][v]
            ser.append(dict(name=label, x=a["tau_s"], y=a["mean"], color=color))
        line_chart(FIG / f"case_{un['tool']}.svg", ser,
                   title=f"Case {un['tool']} ({res['cases'][un['tool']]}): raw {ARM} under causal masking",
                   xlabel="tau (s)", ylabel="RUL (s)", w=560, h=330)


# ------------------------------------------------------------------------------------------------ main
def main():
    us_in, us_out = units("inner"), units("outer")
    checked = 0
    for k in FOLDS:  # elapsed baseline = the fit's own life_s; it must come from training tools only
        for role in ("inner0", "inner1", "inner2", "inner3", "refit"):
            r = fit_meta(k, ARM, role)
            assert not set(r["query_scope"]) & set(r["fit_scope"]), (k, role)
            checked += 1
    mond = mondrian(us_in, us_out)
    res = {"inner": evaluate(us_in), "outer": evaluate(us_out), "mondrian_scales": mond}
    res["masking_outer"] = masking(us_out)
    res["masking_inner"] = masking(us_in)
    res["operational"] = {m: operational(us_in, us_out, m) for m in MODELS}
    res["internals"] = model_internals()
    res["training_scope_checks"] = checked
    res["inspection_variants"] = inspection()
    # transparent case selection on the outer test: typical (median raw MAE), best, largest optimistic error
    mae = res["outer"]["per_tool"][ARM]["mae_s"]
    bias = res["outer"]["per_tool"][ARM]["bias_s"]
    srt = sorted(mae, key=mae.get)
    res["cases"] = {srt[0]: "best tool (lowest MAE)", srt[len(srt) // 2]: "typical tool (median MAE)",
                    max(bias, key=bias.get): "largest optimistic bias"}
    ph = json.loads((OUT / "posthoc.json").read_text())
    figures(res, us_out, us_in, res["masking_outer"], ph)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1, default=float))
    for part in ("inner", "outer"):
        p = res[part]["point"]["overall"]
        print(part, {m: (round(p[m]["mae_s"]), round(p[m]["mape_pct"], 1), round(p[m]["nmae_pct"], 1),
                         round(p[m].get("skill_vs_elapsed", 0), 3)) for m in MODELS})


if __name__ == "__main__":
    main()
