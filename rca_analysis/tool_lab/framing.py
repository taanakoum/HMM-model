"""Run the registered label study (LABEL_REGISTRATION.md): framings A, B and D, controls, RULix, sensitivity.

    python -m rca_analysis.tool_lab.framing [--datasets nonastreda matwi] [--no-rulix]

Writes results/framing.json and results/FRAMING_REPORT.md. CPU only; inner rotations of outer fold 0 only.
"""

import argparse
import json
import time

import numpy as np

from . import common, degradation as A, extended, harness as H, survival as B, wear as WR

ARMS = ("KM-elapsed", "constant", "P-direct", "A-est", "A-meas", "B-weibull", "RULix", "D-capped")
CAP_FRACTION = 0.5


# ----------------------------------------------------------------------------- metrics
def row(rot, u, d, res_u, pred, q10=None, q90=None, cap=None):
    idx = np.array([i for i, e in enumerate(d.ids) if e in res_u], dtype=int)
    y = np.array([res_u[d.ids[i]][0] for i in idx])
    event = bool(res_u[d.ids[idx[0]]][1]) if len(idx) else True
    out = dict(rotation=rot, tool=u, event=event, idx=idx.tolist(), y=y.tolist(), pred=np.asarray(pred)[idx].tolist(),
               tau=d.tau[idx].tolist(), op=d.operation[idx].tolist(), end=float(d.tau[idx][0] + y[0]) if len(idx) else None)
    if q10 is not None:
        out["q10"], out["q90"] = np.asarray(q10)[idx].tolist(), np.asarray(q90)[idx].tolist()
    if cap is not None:
        out["cap"] = cap
    return out


def summarise(rows, ref_rows=None):
    exact = [r for r in rows if r["event"] and r["y"]]
    cens = [r for r in rows if not r["event"] and r["y"]]
    mae = {}
    third = {0: [], 1: [], 2: []}
    cover = []
    for r in exact:
        y, p = np.array(r["y"]), np.array(r["pred"])
        mae.setdefault(r["tool"], []).append(np.mean(np.abs(p - y)))
        frac = np.array(r["tau"]) / r["end"]
        for b in range(3):
            m = (frac >= b / 3) & (frac < (b + 1) / 3)
            if m.any():
                third[b].append(np.mean(np.abs(p[m] - y[m])))
        if "q10" in r:
            cover.append(np.mean((np.array(r["q10"]) <= y) & (y <= np.array(r["q90"]))))
    per_tool = {u: float(np.mean(v)) for u, v in mae.items()}
    out = dict(equal_tool_mae=float(np.mean(list(per_tool.values()))) if per_tool else None, per_tool=per_tool,
               thirds=[float(np.mean(v)) if v else None for v in third.values()],
               coverage80=float(np.mean(cover)) if cover else None, n_exact=len(per_tool), n_censored=len(cens))
    if cens:
        out["censored_hinge"] = float(np.mean([np.mean(np.maximum(0, np.array(r["y"]) - np.array(r["pred"])))
                                               for r in cens]))
        if "q90" in cens[0]:
            out["censored_not_contradicted"] = float(np.mean([np.mean(np.array(r["q90"]) >= np.array(r["y"]))
                                                              for r in cens]))
    out["c_index"] = c_index(rows)
    if "cap" in (exact[0] if exact else {}):
        cap = exact[0]["cap"]
        out["capped_mae"] = float(np.mean([np.mean(np.abs(np.minimum(r["pred"], r["cap"]) - np.minimum(r["y"], r["cap"])))
                                           for r in exact]))
    return out


def c_index(rows):
    """Cross-tool concordance at matched operation index (pairs of different tools only)."""
    at = {}
    for r in rows:
        for op, y, p in zip(r["op"], r["y"], r["pred"]):
            at.setdefault(op, []).append((r["tool"], y, r["event"], p))
    conc = comp = 0.0
    for items in at.values():
        for i in range(len(items)):
            for j in range(len(items)):
                ti, yi, ei, pi = items[i]
                tj, yj, ej, pj = items[j]
                if ti == tj or not ei or not yi < yj:
                    continue
                comp += 1
                conc += 1.0 if pi < pj else 0.5 if pi == pj else 0.0
    return float(conc / comp) if comp else None


def paired(a, b, n=1000, seed=0):
    tools = sorted(set(a) & set(b))
    d = np.array([a[u] - b[u] for u in tools])
    if not len(d):
        return None
    boots = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return dict(delta=float(d.mean()), lo=float(np.quantile(boots, .025)), hi=float(np.quantile(boots, .975)),
                wins=int((d < 0).sum()), tools=len(d))


# ----------------------------------------------------------------------------- arms
def tuned_direct(ds, r, data, lab, train, transform=None):
    """P-arm ridge on (optionally transformed) labels with the wp02 tuning rule; returns predict(d)."""
    lab_t = {u: {e: (transform(y) if transform else y) for e, y in lab[u].items()} for u in train}
    tune = [u for u in H.tuning_tools(ds, r, train)]
    core = sorted(set(train) - set(tune))
    cctx = H.context({u: data[u] for u in core}, H.ARMS["P"])
    scores = []
    for p in H.PENALTIES:
        m = H.fit_arm(data, lab_t, core, "P", p, cctx)
        scores.append((float(np.mean([np.mean(np.abs(H.predict_s(m, data[u], "P", cctx)[H.labelled(data[u], lab_t[u])[0]]
                                                     - H.labelled(data[u], lab_t[u])[1])) for u in tune])), p))
    p = min(scores)[1]
    ctx = H.context({u: data[u] for u in train}, H.ARMS["P"])
    m = H.fit_arm(data, lab_t, train, "P", p, ctx)
    return lambda d: H.predict_s(m, d, "P", ctx)


def rulix_rotation(data, exact, train, val_tools, res):
    from rulix import RULix

    from .rulix_probe import channels
    units = [u for u in train if exact.get(u)]
    stack = np.vstack([channels(data[u]) for u in units])
    mean = np.nanmean(np.where(np.isfinite(stack), stack, np.nan), axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)

    def seq(u, lab):
        x = channels(data[u])
        x = np.where(np.isfinite(x), x, mean)
        idx = np.array([i for i, e in enumerate(data[u].ids) if e in lab], dtype=int)
        return x, idx
    X, Y = [], []
    for u in units:
        x, idx = seq(u, exact[u])
        X.append(x[idx].astype(np.float32))
        Y.append(np.array([exact[u][data[u].ids[i]] for i in idx], np.float32))
    model = RULix(device="cpu").fit(X, Y)
    out = {}
    for u in val_tools:
        x, idx = seq(u, res[u])
        full = np.full(len(data[u].ids), np.nan)
        if len(idx):
            full[idx] = np.asarray(model.predict([x[idx].astype(np.float32)])[0]["rul"], float)
        out[u] = np.maximum(full, 0)
    return out


# ----------------------------------------------------------------------------- study
def study(ds, data, fold, obs, grid, primary, use_rulix, log, wear_rows=None):
    """All arms for every W in grid. Returns {W: {arm: rows}}, plus A diagnostics."""
    rows = {W: {a: [] for a in ARMS} for W in grid}
    diag = []
    ends = {W: WR.endpoints(data, obs, W) for W in grid}
    res = {W: WR.residual_labels(data, ends[W]) for W in grid}
    for r, rot in enumerate(fold["inner"]):
        train = [u for u in rot["train"] if u in ends[primary]]
        val = [u for u in rot["validation"] if u in ends[primary]]
        span = [float(data[u].tau[-1]) for u in train]
        fa = A.fit(ds, r, data, obs, train, span)
        diag.append(dict(rotation=r, c=fa.c, beta=fa.beta, alpha=fa.alpha, s_meas=fa.s_meas, s_est=fa.s_est,
                         sigma_b2=fa.sigma_b2, penalty=fa.penalty))
        if wear_rows is not None:  # wear-state estimation on validation tools
            mean_w = np.mean([np.mean(list(obs[u].values())) for u in train if obs[u]])
            for u in val:
                idx, y = H.labelled(data[u], obs[u])
                est = fa.estimate(data[u])[idx]
                keep = np.isfinite(est)
                wear_rows.append(dict(tool=u, y=y[keep].tolist(), est=est[keep].tolist(),
                                      const=[float(mean_w)] * int(keep.sum())))
        a_pred = {m: {u: A.predict_tool(fa, data[u], obs[u], grid, m, seed=r) for u in val} for m in ("est", "meas")}
        for W in grid:
            e_tr = {u: ends[W][u] for u in train}
            km = WR.km_median([e.time for e in e_tr.values()], [e.event for e in e_tr.values()])
            exact = WR.exact_only({u: res[W][u] for u in train})
            for u in val:
                d = data[u]
                rows[W]["KM-elapsed"].append(row(r, u, d, res[W][u], np.maximum(km - d.tau, 0)))
            if len(exact) >= 3:
                cmean = float(np.mean([np.mean(list(v.values())) for v in exact.values()]))
                direct = tuned_direct(ds, r, data, exact, sorted(exact))
                cap = CAP_FRACTION * km
                capped = tuned_direct(ds, r, data, exact, sorted(exact), transform=lambda y, c=cap: min(y, c))
                for u in val:
                    d = data[u]
                    rows[W]["constant"].append(row(r, u, d, res[W][u], np.full(len(d.ids), cmean)))
                    rows[W]["P-direct"].append(row(r, u, d, res[W][u], direct(d), cap=cap))  # cap: capped metric only
                    rows[W]["D-capped"].append(row(r, u, d, res[W][u], capped(d), cap=cap))
                if use_rulix:
                    rx = rulix_rotation(data, exact, train, val, res[W])
                    for u in val:
                        rows[W]["RULix"].append(row(r, u, data[u], res[W][u], rx[u]))
            pb, _ = B.fit_rotation(ds, r, data, {u: res[W][u] for u in data if res[W].get(u)}, train)
            for u in val:
                d = data[u]
                med, lo, hi = pb(u)
                rows[W]["B-weibull"].append(row(r, u, d, res[W][u], med, lo, hi))
                for m, name in (("est", "A-est"), ("meas", "A-meas")):
                    q = np.array([p[W] for p in a_pred[m][u]])
                    rows[W][name].append(row(r, u, d, res[W][u], q[:, 0], q[:, 1], q[:, 2]))
        log(f"  {ds} rotation {r}: c={fa.c} beta={fa.beta:.2f} sigma_B^2={fa.sigma_b2:.1f}")
    return rows, ends, diag


def current_label_D(ds, data_rel, fold, log):
    """D on the current labels: P-direct vs capped, scored uncapped and capped."""
    lab = common.labels(ds, data_rel)
    out = {"P-direct": [], "D-capped": []}
    for r, rot in enumerate(fold["inner"]):
        train, val = rot["train"], rot["validation"]
        life = [np.mean([data_rel[u].tau[list(data_rel[u].ids).index(e)] + y for e, y in lab[u].items()]) for u in train]
        cap = CAP_FRACTION * float(np.median(life))
        direct = tuned_direct(ds, r, data_rel, lab, train)
        capped = tuned_direct(ds, r, data_rel, lab, train, transform=lambda y, c=cap: min(y, c))
        for u in val:
            d = data_rel[u]
            resu = {e: (y, True) for e, y in lab[u].items()}
            out["P-direct"].append(row(r, u, d, resu, direct(d), cap=cap))
            out["D-capped"].append(row(r, u, d, resu, capped(d), cap=cap))
    return {k: summarise(v) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["nonastreda", "matwi"])
    ap.add_argument("--no-rulix", action="store_true")
    a = ap.parse_args(argv)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)
    t0 = time.monotonic()
    dirs = common.build_cache(a.datasets, log=log)
    use_rulix = not a.no_rulix
    if use_rulix:
        try:
            import rulix  # noqa: F401
        except ImportError:
            use_rulix = False
    out = dict(registration="LABEL_REGISTRATION.md", datasets={})
    for ds in a.datasets:
        rel = common.load(ds, dirs[ds])
        data = extended.build(rel, log=log) if ds == "nonastreda" else rel
        fold = common.folds(ds)
        obs = WR.observations(ds, data)
        grid, primary = WR.GRID[ds], WR.PRIMARY[ds]
        log(f"{ds}: {sum(map(len, obs.values()))} wear readings; grid {grid}, primary {primary}")
        wear_rows = []
        rows, ends, diag = study(ds, data, fold, obs, grid, primary, use_rulix, log, wear_rows)
        res = dict(primary=primary, diag=diag, thresholds={})
        for W in grid:
            S = {arm: summarise(rr) for arm, rr in rows[W].items() if rr}
            km_t = S["KM-elapsed"]["per_tool"]
            for arm, s in S.items():
                if s["equal_tool_mae"] and S["KM-elapsed"]["equal_tool_mae"]:
                    s["skill_vs_km"] = 1 - s["equal_tool_mae"] / S["KM-elapsed"]["equal_tool_mae"]
                s["vs_km"] = paired(s["per_tool"], km_t) if arm != "KM-elapsed" else None
                s["vs_P_direct"] = paired(s["per_tool"], S["P-direct"]["per_tool"]) if "P-direct" in S and arm != "P-direct" else None
            e = ends[W]
            tr = [u for u in fold["train"] if u in e]
            res["thresholds"][W] = dict(arms=S, censored=sorted(u for u in tr if not e[u].event),
                                        lifetime_cv=float(np.std([e[u].time for u in tr if e[u].event])
                                                          / np.mean([e[u].time for u in tr if e[u].event])))
            log(f"{ds} W={W:.0f}: " + ", ".join(f"{k} {v['equal_tool_mae']:.0f}" for k, v in S.items() if v["equal_tool_mae"]))
        y = np.concatenate([w["y"] for w in wear_rows])
        est = np.concatenate([w["est"] for w in wear_rows])
        cst = np.concatenate([w["const"] for w in wear_rows])
        res["wear_state"] = dict(
            est_mae=float(np.mean([np.mean(np.abs(np.array(w["est"]) - w["y"])) for w in wear_rows])),
            const_mae=float(np.mean([np.mean(np.abs(np.array(w["const"]) - w["y"])) for w in wear_rows])),
            est_r2=float(1 - np.mean((est - y) ** 2) / np.var(y)), const_r2=float(1 - np.mean((cst - y) ** 2) / np.var(y)))
        # sensitivity at the primary threshold: no interpolation; MATWI all wear types
        sens = {}
        e0 = ends[primary]
        e1 = WR.endpoints(data, obs, primary, interpolate=False)
        common_t = [u for u in fold["train"] if u in e0 and u in e1 and e0[u].event and e1[u].event]
        sens["no_interpolation"] = dict(mean_abs_shift_s=float(np.mean([abs(e0[u].time - e1[u].time) for u in common_t])),
                                        censored=sorted(u for u in fold["train"] if u in e1 and not e1[u].event))
        if ds == "matwi":
            obs_all = WR.observations(ds, data, all_types=True)
            e2 = WR.endpoints(data, obs_all, primary)
            ct = [u for u in fold["train"] if u in e0 and u in e2 and e0[u].event and e2[u].event]
            sens["all_wear_types"] = dict(mean_abs_shift_s=float(np.mean([abs(e0[u].time - e2[u].time) for u in ct])) if ct else None,
                                          censored=sorted(u for u in fold["train"] if u in e2 and not e2[u].event))
            rows_all, _, _ = study(ds, data, fold, obs_all, (primary,), primary, False, log)
            sens["all_wear_types"]["arms"] = {k: summarise(v)["equal_tool_mae"] for k, v in rows_all[primary].items() if v}
        res["sensitivity"] = sens
        res["D_current_labels"] = current_label_D(ds, rel, fold, log)
        res["rows"] = {str(W): rows[W] for W in grid}
        out["datasets"][ds] = res
    out["seconds"] = time.monotonic() - t0
    R = common.LAB / "results"
    R.mkdir(exist_ok=True)
    (R / "framing.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (R / "FRAMING_REPORT.md").write_text(report(out), encoding="utf-8")
    log(f"done in {out['seconds']:.0f} s")


def f0(x):
    return "-" if x is None else f"{x:,.0f}"


def report(out):
    L = ["# Label study: framings A, B, D (registered in LABEL_REGISTRATION.md)", "",
         "Inner out-of-fold, outer fold 0 source tools. MAE in seconds over uncensored validation tools (equal-tool); "
         "skill = 1 - MAE / MAE(KM-elapsed); C = cross-tool concordance at matched operation; cov = 80 % interval "
         "coverage; hinge = censored-tool lower-bound violation (s). Paired intervals are descriptive.", ""]
    for ds, r in out["datasets"].items():
        L += [f"## {ds}", ""]
        for W, t in r["thresholds"].items():
            tag = " (primary)" if float(W) == r["primary"] else ""
            L += [f"### W = {float(W):.0f} um{tag}: censored {', '.join(t['censored']) or 'none'}; lifetime CV "
                  f"{t['lifetime_cv']:.2f}", "",
                  "| arm | MAE | early / mid / late | skill | vs KM [95 %] | C | cov | hinge |",
                  "|---|---:|---|---:|---|---:|---:|---:|"]
            for arm, s in t["arms"].items():
                vk = s.get("vs_km")
                L.append(f"| {arm} | {f0(s['equal_tool_mae'])} | {' / '.join(f0(x) for x in s['thirds'])} | "
                         f"{s.get('skill_vs_km', float('nan')):+.2f} | "
                         + (f"{vk['delta']:+,.0f} [{vk['lo']:+,.0f}, {vk['hi']:+,.0f}]" if vk else "ref") + " | "
                         + (f"{s['c_index']:.2f}" if s["c_index"] is not None else "-") + " | "
                         + (f"{s['coverage80']:.0%}" if s["coverage80"] is not None else "-") + " | "
                         + (f0(s.get("censored_hinge")) if "censored_hinge" in s else "-") + " |")
            if "D-capped" in t["arms"] and "capped_mae" in t["arms"]["D-capped"]:
                Dc, Pd = t["arms"]["D-capped"], t["arms"].get("P-direct", {})
                L.append(f"\nD-capped: capped-metric MAE {f0(Dc['capped_mae'])} vs its uncapped {f0(Dc['equal_tool_mae'])}; "
                         f"P-direct capped-metric {f0(Pd.get('capped_mae'))}; early third D {f0(Dc['thirds'][0])} vs "
                         f"P-direct {f0(Pd.get('thirds', [None])[0])}.")
            L.append("")
        w = r["wear_state"]
        L += [f"**Wear-state estimation (validation tools).** calibrated estimate MAE {w['est_mae']:.1f} um "
              f"(R² {w['est_r2']:.2f}) vs constant {w['const_mae']:.1f} um (R² {w['const_r2']:.2f}).", ""]
        dc = r["D_current_labels"]
        L += [f"**D on current labels.** P-direct uncapped {f0(dc['P-direct']['equal_tool_mae'])} (early "
              f"{f0(dc['P-direct']['thirds'][0])}); D-capped uncapped {f0(dc['D-capped']['equal_tool_mae'])} (early "
              f"{f0(dc['D-capped']['thirds'][0])}), capped-metric {f0(dc['D-capped'].get('capped_mae'))} vs P-direct "
              f"capped-metric {f0(dc['P-direct'].get('capped_mae'))}.", ""]
        L += ["**Sensitivity (primary W).** " + json.dumps({k: {kk: vv for kk, vv in v.items()} for k, v in r["sensitivity"].items()},
                                                          default=lambda x: round(x, 1)), ""]
        L += ["**A diagnostics per rotation.** " + "; ".join(f"r{d['rotation']}: c={d['c']}, beta={d['beta']:.2f}, "
                                                          f"sigma_est={d['s_est']:.1f}, sigma_meas={d['s_meas']:.1f}"
                                                          for d in r["diag"]), ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
