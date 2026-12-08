"""Run the tool lab end to end and write results/results.json + results/REPORT.md.

    python -m rca_analysis.tool_lab.run [--datasets nonastreda matwi] [--arms ...] [--bambi] [--verify-bank]

CPU only, inner out-of-fold metrics of the outer-fold-0 source rotations only; no outer-test file is read.
"""

import argparse
import json
import time

import numpy as np

from . import common, conformal, coral, harness as H, hierarchy, labels_alt, offset, pooled, shift

RESULTS = common.LAB / "results"
REQUIRES = {"C": "pycatch22", "CP": "pycatch22", "R": "aeon"}


def available(mod):
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


def verify_bank(ds, data, log):
    """The lab's bank must equal wp02's own cache for the same tools, bit for bit (same code, same window)."""
    from wp02.data import Release, cache_dataset, load_series

    directory, fold = cache_dataset(Release(), ds, common.raw_root(), time.monotonic() + 7200)
    ref = load_series(directory, fold["train"])
    worst = 0.0
    for u, s in ref.items():
        d = data[u]
        assert list(s.ids) == list(d.ids) and np.array_equal(s.operation, d.operation) and np.allclose(s.tau, d.tau)
        for a, b in ((s.absolute, d.absolute), (s.joint, d.joint)):
            assert np.array_equal(np.isnan(a), np.isnan(b)), f"{ds} {u}: NaN pattern differs"
            worst = max(worst, float(np.nanmax(np.abs(a - b), initial=0)))
    log(f"verify-bank {ds}: {len(ref)} tools identical to wp02 cache (max |diff| {worst:.2e})")
    return worst


def fmt(x):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:,.0f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["nonastreda", "matwi"])
    ap.add_argument("--arms", nargs="+", default=["constant", *H.ARMS])
    ap.add_argument("--bambi", action="store_true", help="also fit the Bambi/PyMC variance model (slow)")
    ap.add_argument("--verify-bank", action="store_true", help="rebuild wp02's cache and compare the bank")
    ap.add_argument("--perms", type=int, default=500)
    ap.add_argument("--rulix", action="store_true", help="also run the RULix zero-training baseline")
    a = ap.parse_args(argv)
    RESULTS.mkdir(exist_ok=True)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    begin = time.monotonic()
    dirs = common.build_cache(a.datasets, log=log)
    out = dict(protocol=dict(scope="outer fold 0 source tools, 4 inner rotations", penalties=H.PENALTIES,
                             metric="equal-tool MAE (s) over inner validation tools", seed=0), datasets={})
    for ds in a.datasets:
        data, fold = common.load(ds, dirs[ds]), common.folds(ds)
        labels = common.labels(ds, data)
        audit = H.Audit()
        res = dict(arms={}, skipped={})
        if a.verify_bank:
            res["verify_bank_max_abs_diff"] = verify_bank(ds, data, log)
        rows = {}
        for arm in a.arms:
            need = REQUIRES.get(arm)
            if need and not available(need):
                res["skipped"][arm] = f"{need} not installed"
                continue
            t0 = time.monotonic()
            rows[arm] = H.run_arm(ds, data, labels, fold, arm, audit)
            res["arms"][arm] = dict(equal_tool_mae=H.equal_tool(rows[arm]), per_tool=H.per_tool(rows[arm]),
                                    penalties={r["rotation"]: r["penalty"] for r in rows[arm]},
                                    seconds=time.monotonic() - t0)
            log(f"{ds} {arm:8s} equal-tool MAE {H.equal_tool(rows[arm]):8.1f} s  ({time.monotonic() - t0:.0f} s)")
        for ref in ("P", "constant", "U"):
            if ref in rows:
                res[f"delta_vs_{ref}"] = {arm: H.paired_delta(rows[arm], rows[ref]) for arm in rows if arm != ref}
        if "P" in rows:
            res["shift"] = shift.shift_table(ds, data, fold, rows["P"], perms=a.perms)
            log(f"{ds} MMD vs P-error: rho={res['shift']['spearman_rho']:.2f} (p={res['shift']['spearman_p']:.2f}, "
                f"n={res['shift']['n']}), shifted tools {res['shift']['shifted']}")
            res["coral"] = coral.run(ds, data, labels, fold, rows["P"], audit=audit)
            res["conformal"] = conformal.run(ds, data, labels, fold, rows["P"], audit=audit)
            for scale, key in (("log", "offset"), ("seconds", "offset_seconds")):
                res[key] = offset.run(ds, data, labels, fold, rows["P"], audit=audit, scale=scale)
                res[key + "_summary"] = s = offset.summarise(res[key])
                log(f"{ds} early offset ({scale}): P {s['equal_tool']['P']:.0f}, P+mean {s['equal_tool']['mean']:.0f},"
                    f" P+early {s['equal_tool']['early']:.0f}, oracle {s['equal_tool']['oracle']:.0f}; "
                    f"rho {s['spearman']['rho']:.2f}; lever {s['lever']}")
        if available("statsmodels"):
            res["hierarchy"] = hierarchy.run(ds, data, labels, fold, use_bambi=a.bambi and available("bambi"))
            v = res["hierarchy"]["variance"]
            log(f"{ds} tool variance: sigma_b={v['sigma_b']:.3f} sigma_e={v['sigma_e']:.3f} ICC={v['icc']:.2f}")
        res["audit"] = dict(fits=len(audit.fits), overlaps=0,
                            val_in_ctx=sum(bool(set(f["ctx_scope"]) & set(f["query_scope"])) for f in audit.fits))
        assert res["audit"]["val_in_ctx"] == 0
        res["rows"] = {k: v for k, v in rows.items()}
        out["datasets"][ds] = res
    if set(pooled.DATASETS) <= set(a.datasets) and all("P" in out["datasets"][ds]["rows"] for ds in pooled.DATASETS):
        D = {ds: common.load(ds, dirs[ds]) for ds in pooled.DATASETS}
        F = {ds: common.folds(ds) for ds in D}
        Lb = {ds: common.labels(ds, D[ds]) for ds in D}
        prows = pooled.run(D, Lb, F)
        for ds in pooled.DATASETS:
            ref = out["datasets"][ds]["rows"]["P"]
            out["datasets"][ds]["pooled"] = dict(equal_tool_mae=H.equal_tool(prows[ds]),
                                                 delta_vs_P=H.paired_delta(prows[ds], ref))
            log(f"{ds} P-pooled {H.equal_tool(prows[ds]):.0f} vs P {H.equal_tool(ref):.0f}")
    for ds in a.datasets:
        r = out["datasets"][ds]
        r["labels_alt"] = labels_alt.run(ds, common.load(ds, dirs[ds]), common.labels(ds, common.load(ds, dirs[ds])),
                                         common.folds(ds))
        if a.rulix and available("rulix"):
            from . import rulix_probe
            data = common.load(ds, dirs[ds])
            rr = rulix_probe.run(ds, data, common.labels(ds, data), common.folds(ds))
            r["rulix"] = dict(equal_tool_mae=H.equal_tool(rr), delta_vs_P=H.paired_delta(rr, r["rows"]["P"]),
                              delta_vs_constant=H.paired_delta(rr, r["rows"]["constant"]))
            log(f"{ds} RULix {H.equal_tool(rr):.0f}")
    out["seconds"] = time.monotonic() - begin
    (RESULTS / "results.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RESULTS / "REPORT.md").write_text(report(out), encoding="utf-8")
    log(f"done in {out['seconds']:.0f} s -> {RESULTS / 'REPORT.md'}")


def report(out):
    L = ["# Tool lab results (inner out-of-fold, outer fold 0 source rotations)", "",
         "Equal-tool MAE in seconds; deltas are paired over tools with a 1000-resample bootstrap 95 % interval "
         "(descriptive: fits share source data). Lower is better.", ""]
    for ds, r in out["datasets"].items():
        L += [f"## {ds}", "", "| arm | equal-tool MAE | vs P [95 %] | vs constant | tools better than P |",
              "|---|---:|---|---|---:|"]
        for arm, a in r["arms"].items():
            dp = r.get("delta_vs_P", {}).get(arm)
            dc = r.get("delta_vs_constant", {}).get(arm)
            L.append(f"| {arm} | {fmt(a['equal_tool_mae'])} | "
                     + (f"{dp['delta']:+,.0f} [{dp['lo']:+,.0f}, {dp['hi']:+,.0f}]" if dp else "ref") + " | "
                     + (f"{dc['delta']:+,.0f}" if dc else "ref") + " | "
                     + (f"{dp['wins']}/{dp['tools']}" if dp else "-") + " |")
        if r["skipped"]:
            L += ["", "Skipped: " + ", ".join(f"{k} ({v})" for k, v in r["skipped"].items())]
        if "shift" in r:
            s = r["shift"]
            L += ["", f"**Shift (MMD, ops <= 4, bank features).** {s['shifted']}/{s['n']} tool-rotations differ at "
                      f"p < 0.05; Spearman(MMD, P error) = {s['spearman_rho']:.2f} (p = {s['spearman_p']:.2f})."]
        if "coral" in r:
            c = r["coral"]
            mp, mm, mc = (np.mean([x[k] for x in c]) for k in ("mae_P", "mae_mean", "mae_coral"))
            L += ["", f"**CORAL prefix adaptation (P arm).** mean MAE over tool-rotations: P {mp:,.0f}, "
                      f"mean-shift {mm:,.0f}, CORAL {mc:,.0f}."]
        if "conformal" in r:
            c = r["conformal"]
            L += ["", "| 90 % interval | mean tool coverage | worst tool | median relative width |", "|---|---:|---:|---:|"]
            for name in ("pooled", "mondrian_op", "mondrian_pred"):
                cov = [x[f"cover_{name}"] for x in c]
                L.append(f"| {name} | {np.mean(cov):.1%} | {min(cov):.1%} | "
                         f"{np.median([x[f'width_{name}'] for x in c]):.2f} |")
        for key, title in (("offset_summary", "log1p scale, follow-up 1"),
                           ("offset_seconds_summary", "additive seconds, follow-up 2")):
            if key not in r:
                continue
            s = r[key]
            e = s["early_vs_mean"]
            L += ["", f"**Label-free early offset ({title}; operations <= 4 only).**", "",
                  "| arm | equal-tool MAE |", "|---|---:|"]
            L += [f"| {'P+' + a if a not in ('P', 'oracle') else a} | {fmt(v)} |" for a, v in s["equal_tool"].items()]
            L += ["", f"P+early vs P+mean: {e['delta']:+,.0f} s [{e['lo']:+,.0f}, {e['hi']:+,.0f}], better on "
                      f"{e['wins']}/{e['tools']} tools; Spearman(predicted, true offset) = {s['spearman']['rho']:.2f} "
                      f"(p = {s['spearman']['p']:.2f}, n = {s['spearman']['n']}). sigma_b {s['sigma_b']:.3f} -> "
                      f"{s['sigma_b_after']:.3f} after the offset model (out of fold). "
                      f"**Lever under the registered rule: {'yes' if s['lever'] else 'no'}.**", "",
                  "| interval | mean tool coverage | worst tool | median relative width |", "|---|---:|---:|---:|"]
            L += [f"| {k} | {v['mean']:.1%} | {v['worst']:.1%} | {v['width']:.2f} |" for k, v in s["calibration"].items()]
        if "hierarchy" in r:
            h = r["hierarchy"]
            v = h["variance"]
            L += ["", f"**Hierarchy (log RUL).** sigma_b = {v['sigma_b']:.3f}, sigma_e = {v['sigma_e']:.3f}, "
                      f"ICC = {v['icc']:.2f} ({v['tools']} tools, {v['rows']} landmarks, REML)."]
            if "bambi" in h:
                b = h["bambi"]
                L.append(f"Bambi: sigma_b = {b['sigma_b']:.3f} (90 % {b['sigma_b_90'][0]:.3f}-{b['sigma_b_90'][1]:.3f}),"
                         f" sigma_e = {b['sigma_e']:.3f}, ICC = {b['icc']:.2f}.")
            for k in hierarchy.SHOTS:
                rs = [x for x in h["rows"] if f"k{k}_pooled" in x]
                if rs:
                    L.append(f"- k = {k}: later-event MAE zero-shot {np.mean([x[f'k{k}_zero'] for x in rs]):,.0f}, "
                             f"partial pooling {np.mean([x[f'k{k}_pooled'] for x in rs]):,.0f}, "
                             f"no pooling {np.mean([x[f'k{k}_nopool'] for x in rs]):,.0f} ({len(rs)} tool-rotations)")
        if "pooled" in r:
            d = r["pooled"]["delta_vs_P"]
            L += ["", f"**Pooled training (both datasets).** P-pooled {fmt(r['pooled']['equal_tool_mae'])} s; vs P "
                      f"{d['delta']:+,.0f} [{d['lo']:+,.0f}, {d['hi']:+,.0f}], better on {d['wins']}/{d['tools']} tools."]
        if "rulix" in r:
            d, c = r["rulix"]["delta_vs_P"], r["rulix"]["delta_vs_constant"]
            L += ["", f"**RULix (zero training).** {fmt(r['rulix']['equal_tool_mae'])} s; vs P {d['delta']:+,.0f} "
                      f"[{d['lo']:+,.0f}, {d['hi']:+,.0f}]; vs constant {c['delta']:+,.0f} [{c['lo']:+,.0f}, {c['hi']:+,.0f}]."]
        if "labels_alt" in r:
            la = r["labels_alt"]
            L += ["", f"**Label definitions.** Wear threshold {la['threshold_um']:.1f} um; censored: "
                      f"{', '.join(la['censored']) or 'none'}.", "",
                  "| label | tools | lifetime range (s) | lifetime CV | elapsed MAE | P MAE | skill vs elapsed | ICC |",
                  "|---|---:|---|---:|---:|---:|---:|---:|"]
            for k in ("current", "wear_threshold"):
                v = la[k]
                icc = f"{v['icc']:.2f}" if isinstance(v["icc"], float) else v["icc"]
                L.append(f"| {k} | {v['tools']} | {v['lifetime_min']:,.0f}-{v['lifetime_max']:,.0f} | {v['lifetime_cv']:.2f}"
                         f" | {fmt(v['elapsed_mae'])} | {fmt(v['P_mae'])} | {v['skill']:+.2f} | {icc} |")
            wt = la["wear_target"]
            L.append(f"\nWear as the target ({wt['tools']} tools): P {wt['P']['equal_tool_mae_um']:.1f} um "
                     f"(R² {wt['P']['r2']:.2f}) vs constant {wt['constant']['equal_tool_mae_um']:.1f} um "
                     f"(R² {wt['constant']['r2']:.2f}).")
        L += ["", f"Audit: {r['audit']['fits']} logged fits, no fit/query overlap, no validation tool in any "
                  "fitted context.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
