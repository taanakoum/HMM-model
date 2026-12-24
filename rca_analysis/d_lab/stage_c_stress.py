"""Chapter 8 stress matrix for the D finalist (D05 state-free expert, seed 0, D11 routing), full lab schedules.

Extends the stage-B views to the spec's schedules where the lab supports them:
  M08 ten fixed schedules per rate; M11 wall delays 15/30/60/120 s and one-operation delay;
  M12 SNR 30/20/10/5 dB, clipping and a stuck channel (feature level); M13 gain +/-5/10/20 % ramps (feature level);
  M15 stale (-8) and adjacent-stage (-1) images; M16 duplicates, permuted equal arrivals and stale replay.
Unsupported in the lab (recorded, not run): M03/M06 (no independent text), M14 (no raw images),
M16 reset clock / zero exposure (no clock independent of tau). M04 = M02 and M05 = M01 (two modalities).
Also reports the 8.1 summaries: change from clean, worst supported subset, area under the M08 degradation curve,
selective risk versus retained fraction, and per-tool worst degradation.

    python -B -m rca_analysis.d_lab.stage_c_stress [--workers 2]
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from . import rate as R
from .common import Data, streams, obs_from, score, per_tool, equal_tool, OUT
from .experts import Expert
from .stage_b import labelled_idx, rows_for, with_pi, cat, population_fallback, views, EXPERTS

NAME = "D05-statefree"
_D = {}


def _init():
    torch.set_num_threads(1)
    _D["D"] = Data()


def _delay(t, obs, d, mods=("F", "I")):
    """Arrival delayed by d seconds of cutting time: visible from the first query with tau >= capture tau + d."""
    out = []
    for o in obs:
        if o["mod"] not in mods or d <= 0:
            out.append(o)
            continue
        j = int(np.searchsorted(t["tau"], o["tau"] + d - 1e-9))
        if j >= len(t["tau"]):
            continue  # arrives after the last query: never delivered
        if j == o["i"] and o["order"] == 0:
            out.append(o)
        else:
            out.append(dict(o, i=max(j, o["i"] + (1 if o["order"] == 2 else 0)), order=0))
    return out


def extended_views(D, val, obs, fns, cal, seed):
    t = D.T[val]
    n = len(t["ids"])
    V = {kk: v for kk, v in views(D, val, obs, fns, cal, seed).items() if not kk.startswith("M08")}
    for p in (0.1, 0.3, 0.5, 0.7, 0.9):
        for s in range(10):
            keep = np.random.default_rng(1000 * s + int(p * 100)).random(len(obs)) >= p
            V[f"M08-random{int(p * 100)}-s{s}"] = [o for o, kk in zip(obs, keep) if kk]
    for d in (15, 30, 60, 120):
        V[f"M11-wall-delay{d}s"] = _delay(t, obs, d)
    Fv, Iv = t["F"].copy(), t["I"]
    rng = np.random.default_rng(seed + 5)
    sdF = np.nanstd(Fv, 0)
    for snr in (30, 20, 10, 5):
        V[f"M12-force-noise{snr}dB"] = obs_from(D, val, {"F": fns["F"](Fv + rng.normal(0, 1, Fv.shape) * sdF / 10 ** (snr / 20)),
                                                        "I": fns["I"](Iv)}, cal)
    head = Fv[:10]
    lo, hi = np.nanquantile(head, 0.1, 0), np.nanquantile(head, 0.9, 0)
    V["M12-force-clip"] = obs_from(D, val, {"F": fns["F"](np.clip(Fv, lo, hi)), "I": fns["I"](Iv)}, cal)
    stuck = Fv.copy()
    cols = np.random.default_rng(seed + 6).choice(Fv.shape[1], Fv.shape[1] // 3, replace=False)
    first = np.array([Fv[np.isfinite(Fv[:, c]), c][0] if np.isfinite(Fv[:, c]).any() else np.nan for c in cols])
    fin = np.isfinite(stuck[:, cols])
    stuck[:, cols] = np.where(fin, first[None, :], np.nan)
    V["M12-force-stuck1of3"] = obs_from(D, val, {"F": fns["F"](stuck), "I": fns["I"](Iv)}, cal)
    for g in (-20, -10, -5, 5, 10, 20):
        ramp = 1 + (g / 100) * (t["tau"] / t["tau"].max())[:, None]
        V[f"M13-force-gain{g:+d}"] = obs_from(D, val, {"F": fns["F"](Fv * ramp), "I": fns["I"](Iv)}, cal)
    V["M15-adjacent-image-1"] = obs_from(D, val, {"F": fns["F"](Fv), "I": fns["I"](Iv[np.maximum(np.arange(n) - 1, 0)])}, cal)
    perm = list(obs)
    np.random.default_rng(seed + 7).shuffle(perm)
    V["M16-permuted"] = sorted(perm, key=lambda o: (o["i"], o["order"]))
    V["M16-stale-replay8"] = obs + [dict(o, i=o["i"] + 8) for o in obs if o["i"] + 8 < n]  # same src: must be ignored
    return V


def rotation(rot):
    D = _D["D"]
    k, r, val, mon, fit = rot["k"], rot["r"], rot["val"], rot["mon"], rot["fit"]
    S, cal, _, fns = streams(D, rot, "ridge", return_fns=True)
    b0, V0, _ = R.population(S, fit, cal, D)
    t = D.T[val]
    idx = labelled_idx(t)
    tau, y = t["tau"][idx], t["y"][idx]
    rows = {u: rows_for(D, u, S[u], cal, b0, V0, {}) for u in fit + [mon, val]}
    kind, family, var, tail = EXPERTS[NAME]
    ex = Expert(kind, family=family, seed=0).fit(with_pi(cat([rows[u] for u in fit]), var), with_pi(rows[mon], var),
                                                tail_weight=tail)
    fb = population_fallback(D, fit, tau)
    out = dict(k=k, r=r, val=val, views={}, selective={})
    for vn, ob in extended_views(D, val, S[val], fns, cal, k * 10 + r).items():
        rv = rows_for(D, val, ob, cal, b0, V0, {}, idx=idx)
        pr = ex.predict(with_pi(rv, var))
        none = rv["n_vis"] == 0
        med = np.where(none, fb["med"], pr["med"])
        lo, hi = np.where(none, fb["lo"], pr["lo"]), np.where(none, fb["hi"], pr["hi"])
        out["views"][vn] = dict(raw=score(tau, y, pr["med"], pr["lo"], pr["hi"]), routed=score(tau, y, med, lo, hi),
                                frac_fallback=float(none.mean()))
        if vn == "M00":
            width = hi - lo
            for keep in (1.0, 0.8, 0.6, 0.4):
                m = width <= np.quantile(width, keep) if keep < 1 else np.ones_like(width, bool)
                out["selective"][str(keep)] = float(np.mean(np.abs(med[m] - y[m])))
    return out


def run(workers):
    D = Data()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex:
        res = []
        for x in ex.map(rotation, D.rotations()):
            res.append(x)
            v = x["views"]
            print(f"fold {x['k']} inner{x['r']} {x['val']}: M00 {v['M00']['routed']['mae']:.0f} "
                  f"M07 {v['M07-none']['routed']['mae']:.0f} M08-90 {v['M08-random90-s0']['routed']['mae']:.0f}", flush=True)
    names = list(res[0]["views"])
    summ, pts = {}, {}
    for vn in names:
        for mode in ("raw", "routed"):
            pt = per_tool([(x["val"], x["views"][vn][mode]) for x in res])
            pts.setdefault(vn, {})[mode] = pt
            summ.setdefault(vn, {})[mode] = equal_tool(pt)
    clean = summ["M00"]["routed"]["mae"]
    delta = {vn: summ[vn]["routed"]["mae"] - clean for vn in names}
    m08 = {0: clean}
    for p in (10, 30, 50, 70, 90):
        m08[p] = float(np.mean([summ[f"M08-random{p}-s{s}"]["routed"]["mae"] for s in range(10)]))
    xs = np.array(sorted(m08)) / 100.0
    auc = float(np.trapz([m08[int(round(q * 100))] for q in xs], xs))
    subsets = {"F+I": "M00", "F only (M04=M02)": "M02-no-image", "I only (M05=M01)": "M01-no-force", "none (M07)": "M07-none"}
    worst_subset = max(subsets, key=lambda s_: summ[subsets[s_]]["routed"]["mae"])
    tools = list(pts["M00"]["routed"])
    tool_worst = {u: max(((vn, pts[vn]["routed"][u]["mae"] - pts["M00"]["routed"][u]["mae"]) for vn in names),
                         key=lambda z: z[1]) for u in tools}
    selective = {kk: float(np.mean([x["selective"][kk] for x in res])) for kk in res[0]["selective"]}
    out = dict(arm=NAME, summary=summ, per_tool=pts, delta_from_clean=delta, m08_curve=m08, m08_auc=auc,
               subsets={s_: summ[v_]["routed"]["mae"] for s_, v_ in subsets.items()}, worst_subset=worst_subset,
               per_tool_worst=tool_worst, selective_mae_by_retained=selective,
               unsupported=["M03", "M06", "M14", "M16-reset-clock", "M16-zero-exposure"],
               rotations=res)
    OUT.mkdir(exist_ok=True)
    (OUT / "stage_c_stress.json").write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    a = sys.argv
    o = run(int(a[a.index("--workers") + 1]) if "--workers" in a else 2)
    for vn, s in o["summary"].items():
        print(f"  {vn:26s} raw {s['raw']['mae']:6.0f} | routed {s['routed']['mae']:6.0f} cov {s['routed'].get('cov90', float('nan')):.2f} "
              f"l600 {s['routed']['last600']['mae']:5.0f} d {o['delta_from_clean'][vn]:+5.0f}")
    print("M08 curve", {kk: round(v) for kk, v in o["m08_curve"].items()}, "AUC", round(o["m08_auc"]))
    print("subsets", {kk: round(v) for kk, v in o["subsets"].items()}, "worst", o["worst_subset"])
    print("selective", {kk: round(v) for kk, v in o["selective_mae_by_retained"].items()})
    print("per-tool worst", {u: (vn, round(d)) for u, (vn, d) in o["per_tool_worst"].items()})
