"""Stage A of the Project D lab: D00 (reproduce the stored frozen path), D02 (robust wear loss), D03 (phase
supervision), D04 (shrinkage rate), with A1rwWF / A1rwWF+M3 / elapsed / median clock on identical events.

    python -B -m rca_analysis.d_lab.stage_a [--workers 6]
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import rate as R
from .common import OUT, ROOT, Data, equal_tool, paired, per_tool, score, streams

READOUTS = ("ridge", "robust", "lag1", "phase", "lag8")
SHRINK = ("unshrunk", "population", "pc4", "pc8", "pc16", "pc32", "eb_nodisc", "eb")
_D = {}


def _init():
    _D["D"] = Data()


def d00(D):
    """Recompute A1rwWF inner OOF metrics from stored predictions; compare with docs/v8/A1rwWF/metrics.json."""
    stored = json.loads((ROOT / "docs/v8/A1rwWF/metrics.json").read_text())["inner"]
    want = stored["point"]["overall"]["A1rwWF"]
    inst, events, units = [], 0, 0
    for rot in D.rotations():
        idx, x, lo, hi = D.stored_rows("A1rwWF", rot["k"], rot["val"])
        t = D.T[rot["val"]]
        inst.append((rot["val"], dict(mae=float(np.mean(np.abs(x - t["y"][idx]))), bias=float(np.mean(x - t["y"][idx])))))
        events += len(idx)
        units += 1
    pt = per_tool(inst)
    et = equal_tool(pt)
    tool_dev = {u: pt[u]["mae"] - stored["per_tool"]["A1rwWF"]["mae_s"][u] for u in pt}
    # elapsed control: which life definition reproduces the stored elapsed MAE?
    el = {}
    for name, sel in (("mean_rest8", "rest"), ("mean_fit7", "fit")):
        ii = []
        for rot in D.rotations():
            life = np.mean([D.T[u]["endpoint"] for u in rot[sel]])
            idx, _, _, _ = D.stored_rows("A1rwWF", rot["k"], rot["val"])
            t = D.T[rot["val"]]
            ii.append((rot["val"], dict(mae=float(np.mean(np.abs(np.maximum(0, life - t["tau"][idx]) - t["y"][idx]))))))
        el[name] = equal_tool(per_tool(ii))["mae"]
    return dict(units=units, events=events, want_units=want["units"], want_events=want["events"],
                mae=et["mae"], want_mae=want["mae_s"], bias=et["bias"], want_bias=want["bias_s"],
                max_abs_tool_dev_s=float(max(abs(v) for v in tool_dev.values())), tool_dev=tool_dev,
                elapsed_variants=el, want_elapsed=want["elapsed_mae_s"],
                reproduced=bool(units == want["units"] and events == want["events"] and abs(et["mae"] - want["mae_s"]) < 0.05
                                and max(abs(v) for v in tool_dev.values()) < 0.05))


def rotation(rot):
    D = _D["D"]
    rng = np.random.default_rng(rot["k"] * 10 + rot["r"])
    val, t = rot["val"], D.T[rot["val"]]
    idx = np.flatnonzero(t["labelled"])
    idx = idx[np.argsort(t["tau"][idx], kind="stable")]
    y, tau = t["y"][idx], t["tau"][idx]
    life = float(np.mean([D.T[u]["endpoint"] for u in rot["fit"]]))  # pipeline life_s: mean of the 7 fit tools (D00)
    med_life = float(np.median([D.T[u]["endpoint"] for u in rot["fit"]]))
    res = dict(k=rot["k"], r=rot["r"], val=val, arms={}, wear={})
    for name in ("A1rwWF", "A1rwWF+M3"):
        _, x, lo, hi = D.stored_rows(name, rot["k"], val)
        res["arms"][name] = score(tau, y, x, lo, hi)
    res["arms"]["elapsed"] = score(tau, y, np.maximum(0, life - tau))
    res["arms"]["median_clock"] = score(tau, y, np.maximum(0, med_life - tau))
    for ro in READOUTS:
        S, cal, wm = streams(D, rot, ro)
        obs = S[val]
        # wear tracking (validation tool, de-attenuated readouts; label-free inputs, labels only for scoring)
        Wv = np.array([o["W"] for o in obs])
        tv = np.array([t["wear"][o["i"]] for o in obs])
        ok = np.isfinite(tv)
        inc = []
        for lag in (1, 4):
            for m in ("F", "I"):
                om = {o["i"]: o["W"] for o in obs if o["mod"] == m}
                d = [(om[i + lag] - om[i]) - (t["wear"][i + lag] - t["wear"][i]) for i in om
                     if i + lag in om and np.isfinite(t["wear"][i]) and np.isfinite(t["wear"][i + lag])]
                inc.append((f"inc{lag}_{m}", float(np.mean(np.abs(d))) if d else np.nan))
        res["wear"][ro] = dict(mae_F=wm["F"], mae_I=wm["I"], mae_all=float(np.mean(np.abs(Wv[ok] - tv[ok]))),
                               cov90=float(np.mean(np.abs(Wv[ok] - tv[ok]) <= 1.645 * np.array([o["sd"] for o in obs])[ok])),
                               rho_F=cal["F"]["rho"], rho_I=cal["I"]["rho"], sigma_F=cal["F"]["sigma"],
                               sigma_I=cal["I"]["sigma"], **dict(inc))
        b0, V0, _ = R.population(S, rot["fit"], cal, D)
        variants = SHRINK if ro == "ridge" else ("eb",)
        for sh in variants:
            med, lo, hi, nll = [], [], [], []
            for i, tq, yy in zip(idx, tau, y):
                vis = R.visible(obs, i)
                if sh in ("eb", "eb_nodisc"):
                    b, V, _ = R.posterior(vis, cal, b0, V0, discount=(sh == "eb"))
                    sm = R.summarize(R.rul_samples(b, V, tq, rng), yy)
                    med.append(sm["med"]), lo.append(sm["lo"]), hi.append(sm["hi"]), nll.append(sm["nll"])
                    continue
                bo = R.ols_line(vis)
                if sh == "population" or bo is None:
                    b = b0
                elif sh == "unshrunk":
                    b = bo
                else:
                    kk, n = int(sh[2:]), len(vis)
                    b = (n * bo + kk * b0) / (n + kk)
                med.append(R.point_rul(b, tq))
            if sh in ("eb", "eb_nodisc"):
                res["arms"][f"D04-{sh}[{ro}]"] = score(tau, y, np.array(med), np.array(lo), np.array(hi), np.array(nll))
            else:
                res["arms"][f"D04-{sh}[{ro}]"] = score(tau, y, np.array(med))
            if sh == "unshrunk":
                res["nonpos_slope_frac"] = float(np.mean([(R.ols_line(R.visible(obs, i)) is not None and
                                                           R.ols_line(R.visible(obs, i))[1] <= 0) for i in idx]))
    return res


def run(workers):
    D = Data()
    out = dict(d00=d00(D))
    print("D00", {k: v for k, v in out["d00"].items() if k != "tool_dev"}, flush=True)
    rots = D.rotations()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex:
        res = list(ex.map(rotation, rots))
    arms = sorted(res[0]["arms"])
    pts = {a: per_tool([(x["val"], x["arms"][a]) for x in res]) for a in arms}
    summ = {a: equal_tool(pts[a]) for a in arms}
    wear = {ro: equal_tool(per_tool([(x["val"], x["wear"][ro]) for x in res])) for ro in READOUTS}
    cmp = {a: {c: paired(pts[a], pts[c]) for c in ("A1rwWF", "A1rwWF+M3", "elapsed")} for a in arms
           if a.startswith("D04")}
    out.update(summary=summ, per_tool=pts, wear=wear, paired=cmp,
               nonpos_slope_frac=float(np.mean([x.get("nonpos_slope_frac", np.nan) for x in res])), rotations=res)
    OUT.mkdir(exist_ok=True)
    (OUT / "stage_a.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    nw = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else min(6, os.cpu_count() or 1)
    o = run(nw)
    print("\nwear (equal-tool, validation):")
    for ro, w in o["wear"].items():
        print(f"  {ro:7s} " + " ".join(f"{k} {v:.1f}" if isinstance(v, float) else "" for k, v in w.items()))
    print("\nRUL (equal-tool inner OOF):")
    for a, s in sorted(o["summary"].items(), key=lambda kv: kv[1]["mae"]):
        print(f"  {a:26s} MAE {s['mae']:.0f} bias {s['bias']:+.0f} cov {s.get('cov90', float('nan')):.2f} "
              f"nll {s.get('nll', float('nan')):.2f} | last {s['last']['mae']:.0f} ({s['last']['bias']:+.0f}) "
              f"l600 {s['last600']['mae']:.0f} ({s['last600']['bias']:+.0f})")
