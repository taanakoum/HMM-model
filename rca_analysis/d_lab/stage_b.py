"""Stage B of the Project D lab: D05 state-free expert (mandatory control), D06 causal CT-HMM expert (+ fixed-
transition HMM and shared-expert controls), D08 output family (piecewise exponential), D09 tail weight, D10 filters
(raw / M3 / uncertainty Kalman), D11 empty-evidence fallback, Chapter 8 stress views and the 8.3 alarm policy.

Staged training (spec 7.5): cross-fitted readout streams -> HMM (<= 100 Adam steps x 3 initialisations, best by monitor
predictive log-likelihood) -> experts (<= 400 full-batch steps, patience 40 on monitor NLL). Development quantities
(M3 gain, Kalman q, alarm threshold) are tuned on leave-one-FIT-tool-out expert predictions, never on the validation
tool. The query of pass i sees force(i) and photos up to pass i-1 (photo i arrives after the forecast).

    python -B -m rca_analysis.d_lab.stage_b --readout ridge --seeds 0 [--workers 2] [--tag screen]
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from . import hmm as HM
from . import rate as R
from .common import (OUT, Data, alarm_outcome, equal_tool, export_rows, holm, obs_from, paired, per_tool, score,
                     streams, tune_theta)
from .experts import Expert

_D, CFG = {}, {}
EXPERTS = {  # name: (kind, family, hmm variant, tail weight)
    "D05-statefree": ("statefree", "lognormal", None, False),
    "D06-shared[ct]": ("shared", "lognormal", "ct", False),
    "D06-hmm[ct]": ("hmm", "lognormal", "ct", False),
    "D06-hmm[fixed]": ("hmm", "lognormal", "fixed", False),
    "D08-pe": ("statefree", "pe", None, False),
    "D09-tail": ("statefree", "lognormal", None, True),
}
FILTERED = ("D05-statefree", "D06-hmm[ct]")
STRESSED = ("D05-statefree", "D06-hmm[ct]")


def _init(cfg):
    torch.set_num_threads(1)
    CFG.update(cfg)
    _D["D"] = Data()


def labelled_idx(t):
    idx = np.flatnonzero(t["labelled"])
    return idx[np.argsort(t["tau"][idx], kind="stable")]


def dedupe(obs):
    seen, out = set(), []
    for o in obs:
        if o["src"] not in seen:
            seen.add(o["src"])
            out.append(o)
    return out


def rows_for(D, u, obs, cal, b0, V0, hmms, with_y=True, idx=None):
    t = D.T[u]
    idx = labelled_idx(t) if idx is None else idx
    obs = dedupe(obs)
    desc, lastw = [], []
    for i in idx:
        d, b, _ = R.descriptors(obs, i, float(t["tau"][i]), cal, b0, V0)
        desc.append(d)
        vis = R.visible(obs, i)
        lastw.append(vis[-1]["W"] if vis else float(b0[0] + b0[1] * t["tau"][i] / 1000.0))
    rows = dict(desc=np.array(desc), tau=t["tau"][idx].astype(float), lastw=np.array(lastw), tool=np.array([u] * len(idx)),
                y=(t["y"][idx] if with_y else None), idx=idx, n_vis=np.array([len(R.visible(obs, i)) for i in idx]))
    queries = [(int(i), float(t["tau"][i])) for i in idx]
    for name, mdl in hmms.items():
        pis, _, _ = HM.query_pis(mdl, obs, queries)
        rows[f"pi[{name}]"] = pis
    return rows


def with_pi(rows, variant):
    r = dict(rows)
    r["pi"] = rows[f"pi[{variant}]"] if variant else np.zeros((len(rows["tau"]), 3))
    return r


def cat(rs):
    return {k: (np.concatenate([r[k] for r in rs]) if rs[0][k] is not None else None) for k in rs[0]}


def population_fallback(D, fit, tau):
    """Empty evidence: empirical survival of the fit tools' endpoints conditional on surviving to tau."""
    L = np.array([D.T[u]["endpoint"] for u in fit])
    med, lo, hi, r600 = [], [], [], []
    for tq in tau:
        rem = L[L > tq] - tq
        if len(rem) == 0:
            rem = np.array([max(L.max() - tq, 0.0) + 1.0])
        med.append(np.median(rem)), lo.append(np.quantile(rem, 0.05)), hi.append(np.quantile(rem, 0.95))
        r600.append(np.mean(rem <= 600))
    return dict(med=np.array(med), lo=np.array(lo), hi=np.array(hi), risk600=np.array(r600))


def m3(med, tau, alpha):
    s = np.empty(len(med))
    s[0] = med[0]
    for j in range(1, len(med)):
        prior = max(0.0, s[j - 1] - (tau[j] - tau[j - 1]))
        s[j] = prior + alpha * (med[j] - prior)
    return s


def kalman(med, tau, R_var, q, L0, P0, n_vis):
    """Uncertainty-weighted endpoint filter: z = tau + T_hat; skip updates without fresh evidence."""
    L, P, out = L0, P0, []
    t_prev = 0.0
    last_n = -1
    for j in range(len(med)):
        P = P + q * max(tau[j] - t_prev, 0.0)
        t_prev = tau[j]
        if n_vis[j] > last_n:  # fresh evidence since the last query
            K = P / (P + R_var)
            L = L + K * (tau[j] + med[j] - L)
            P = (1 - K) * P
            last_n = n_vis[j]
        out.append(max(0.0, L - tau[j]))
    return np.array(out)


def views(D, val, obs, fns, cal, rng_seed):
    """Chapter 8 views available in the lab: {name: obs list}. Unsupported: M03/M06 (no text), M14 (no raw images)."""
    t = D.T[val]
    rng = np.random.default_rng(rng_seed)
    n = len(t["ids"])
    V = {"M00": obs, "M01-no-force": [o for o in obs if o["mod"] != "F"],
         "M02-no-image": [o for o in obs if o["mod"] != "I"], "M07-none": []}
    for p in (0.1, 0.3, 0.5, 0.7, 0.9):
        for s in range(3):
            keep = np.random.default_rng(1000 * s + int(p * 100)).random(len(obs)) >= p
            V[f"M08-random{int(p * 100)}-s{s}"] = [o for o, kk in zip(obs, keep) if kk]
    for L in (1, 3, 5):
        for s in range(3):
            st = int(np.random.default_rng(77 + s + 10 * L).integers(0, max(n - L, 1)))
            V[f"M09-burst{L}-s{s}"] = [o for o in obs if not (st <= o["i"] < st + L)]
    for frac in (0.25, 0.5):
        V[f"M09-prefix{int(frac * 100)}"] = [o for o in obs if o["i"] >= int(frac * n)]
    w = t["wear"]
    hi_w = np.nanmedian(w)
    pdrop = min(1.0, 0.3 / max(np.mean(w[[o["i"] for o in obs]] > hi_w), 1e-6))
    keep = rng.random(len(obs))
    V["M10-informative30"] = [o for o, kk in zip(obs, keep) if not (w[o["i"]] > hi_w and kk < pdrop)]
    V["M11-photo-delay1"] = [dict(o, i=o["i"] + 1) if o["mod"] == "I" else o for o in obs]
    # feature-level perturbations (reported separately from raw-signal perturbations, which the lab cannot do)
    Fv = t["F"].copy()
    sdF = np.nanstd(Fv, 0)
    V["M12-force-noise10dB"] = obs_from(D, val, {"F": fns["F"](Fv + rng.normal(0, 1, Fv.shape) * sdF / 10 ** (10 / 20)),
                                                "I": fns["I"](t["I"])}, cal)
    ramp = 1 + 0.2 * (t["tau"] / t["tau"].max())[:, None]
    V["M13-force-gain+20"] = obs_from(D, val, {"F": fns["F"](Fv * ramp), "I": fns["I"](t["I"])}, cal)
    Ist = t["I"][np.maximum(np.arange(n) - 8, 0)]
    V["M15-stale-image8"] = obs_from(D, val, {"F": fns["F"](Fv), "I": fns["I"](Ist)}, cal)
    V["M16-duplicates"] = obs + [dict(o) for o in obs]
    b5 = V["M09-burst5-s0"]
    drift = obs_from(D, val, {"F": fns["F"](Fv * ramp), "I": fns["I"](t["I"])}, cal)
    keep_i = {o["i"] for o in b5}
    V["M17-burst+drift+delay"] = [dict(o, i=o["i"] + 1) if o["mod"] == "I" else o for o in drift if o["i"] in keep_i]
    return V


def rotation(rot):
    D = _D["D"]
    readout, seeds = CFG["readout"], CFG["seeds"]
    k, r, val, mon, fit = rot["k"], rot["r"], rot["val"], rot["mon"], rot["fit"]
    S, cal, wm, fns = streams(D, rot, readout, return_fns=True)
    b0, V0, _ = R.population(S, fit, cal, D)
    t = D.T[val]
    idx = labelled_idx(t)
    tau, y = t["tau"][idx], t["y"][idx]
    res = dict(k=k, r=r, val=val, arms={}, hmm={}, alarms={}, views={}, sig={}, export={})
    # ---------------- HMMs (staged: after the streams, before the experts)
    hmms = {}
    for var in ("ct", "fixed"):
        mdl, dg = HM.fit({u: S[u] for u in fit}, {u: D.wear_scope(u) for u in fit}, S[mon], K=3,
                         fixed=(var == "fixed"), inits=3, steps=CFG["hmm_steps"], seed=k * 10 + r)
        hmms[var] = mdl
        ll_v, n_v = HM.predictive_loglik(mdl, dedupe(S[val]))
        res["hmm"][var] = dict(val_pred_loglik_per_obs=ll_v / max(n_v, 1), occupancy_entropy=dg["occupancy_entropy"],
                               inits=dg["inits"])
    # state-free predictive log-likelihood of the same readings (rate-line one-step predictive, Gaussian)
    ll = []
    ov = sorted(dedupe(S[val]), key=lambda o: (o["i"], o["order"]))
    for j, o in enumerate(ov):
        b, Vb, _ = R.posterior(ov[:j], cal, b0, V0)
        x = np.array([1.0, o["tau"] / 1000.0])
        var_ = x @ Vb @ x + o["sd"] ** 2
        ll.append(-0.5 * ((o["W"] - x @ b) ** 2 / var_ + np.log(2 * np.pi * var_)))
    res["hmm"]["statefree_line"] = dict(val_pred_loglik_per_obs=float(np.mean(ll)) if ll else None)
    # ---------------- rows
    rows = {u: rows_for(D, u, S[u], cal, b0, V0, hmms) for u in fit + [mon, val]}
    fit_rows = cat([rows[u] for u in fit])
    preds = {}
    light = CFG.get("light", False)  # seed confirmation: mechanism arms only, no filters/views/export
    for name, (kind, family, var, tail) in EXPERTS.items():
        if light and name not in STRESSED:
            continue
        per_seed = []
        for sd in seeds:
            ex = Expert(kind, family=family, seed=sd).fit(with_pi(fit_rows, var), with_pi(rows[mon], var), tail_weight=tail)
            pr = ex.predict(with_pi(rows[val], var))
            per_seed.append((ex, pr))
            m = score(tau, y, pr["med"], pr["lo"], pr["hi"], pr["nll"])
            m["best_step"] = ex.best_step
            res["arms"].setdefault(name, []).append(m)
        preds[name] = per_seed
    # ---------------- D10 filters + alarms, tuned on leave-one-fit-tool-out expert predictions (seed 0)
    for name in (() if light else FILTERED):
        kind, family, var, tail = EXPERTS[name]
        oof = {}
        for u in fit:
            ex = Expert(kind, family=family, seed=seeds[0]).fit(with_pi(cat([rows[v] for v in fit if v != u]), var),
                                                                with_pi(rows[mon], var), tail_weight=tail)
            oof[u] = ex.predict(with_pi(rows[u], var))
        grid = np.round(np.arange(0.05, 1.0001, 0.05), 2)
        alpha = float(min(grid, key=lambda a: np.mean([np.mean(np.abs(m3(oof[u]["med"], rows[u]["tau"], a) - rows[u]["y"]))
                                                         for u in fit])))
        z = np.concatenate([rows[u]["tau"] + oof[u]["med"] - D.T[u]["endpoint"] for u in fit])
        R_var = float(np.var(z))
        rho = float(np.mean([np.corrcoef(a[1:], a[:-1])[0, 1] for a in
                             [rows[u]["tau"] + oof[u]["med"] - D.T[u]["endpoint"] for u in fit] if len(a) > 3]))
        R_var *= (1 + max(rho, 0)) / (1 - min(max(rho, 0), 0.95))
        Lf = np.array([D.T[u]["endpoint"] for u in fit])
        L0, P0 = float(Lf.mean()), float(Lf.var(ddof=1))
        qs = (0.0, 10.0, 100.0, 1000.0)
        q = float(min(qs, key=lambda qq: np.mean([np.mean(np.abs(kalman(oof[u]["med"], rows[u]["tau"], R_var, qq, L0, P0,
                                                                         rows[u]["n_vis"]) - rows[u]["y"])) for u in fit])))
        theta2 = tune_theta([(rows[u]["y"], oof[u]["risk600"]) for u in fit], two=True)
        theta1 = tune_theta([(rows[u]["y"], oof[u]["risk600"]) for u in fit], two=False)
        pr = preds[name][0][1]
        res["arms"][f"D10-M3[{name}]"] = [score(tau, y, m3(pr["med"], tau, alpha))]
        res["arms"][f"D10-kalman[{name}]"] = [score(tau, y, kalman(pr["med"], tau, R_var, q, L0, P0, rows[val]["n_vis"]))]
        res["sig"][name] = dict(m3_alpha=alpha, kalman_q=q, kalman_R=R_var, resid_rho=rho, theta2=theta2, theta1=theta1)
        o2, l2 = alarm_outcome(y, pr["risk600"], theta2, True)
        o1, l1 = alarm_outcome(y, pr["risk600"], theta1, False)
        res["alarms"][name] = dict(two=o2, lead_two=l2, one=o1, lead_one=l1)
    el_r = (np.maximum(0, np.mean([D.T[u]["endpoint"] for u in fit]) - tau) <= 600).astype(float)
    o, ld = alarm_outcome(y, el_r, 0.5, False)
    res["alarms"]["elapsed"] = dict(two=o, lead_two=ld, one=o, lead_one=ld)
    # ---------------- comparators on identical events
    for name in ("A1rwWF", "A1rwWF+M3"):
        _, x, lo, hi = D.stored_rows(name, k, val)
        res["arms"][name] = [score(tau, y, x, lo, hi)]
    life = float(np.mean([D.T[u]["endpoint"] for u in fit]))
    res["arms"]["elapsed"] = [score(tau, y, np.maximum(0, life - tau))]
    fb = population_fallback(D, fit, tau)
    res["arms"]["population-clock"] = [score(tau, y, fb["med"], fb["lo"], fb["hi"])]
    # ---------------- stress views (seed 0 experts; models trained on clean streams)
    V = {} if light else views(D, val, S[val], fns, cal, k * 10 + r)
    for name in (() if light else STRESSED):
        kind, family, var, tail = EXPERTS[name]
        ex = preds[name][0][0]
        for vn, ob in V.items():
            rv = rows_for(D, val, ob, cal, b0, V0, ({var: hmms[var]} if var else {}), idx=idx)
            pr = ex.predict(with_pi(rv, var))
            raw = score(tau, y, pr["med"], pr["lo"], pr["hi"])
            # D11 routing: queries with no visible evidence use the population fallback
            none = rv["n_vis"] == 0
            med = np.where(none, fb["med"], pr["med"])
            lo, hi = np.where(none, fb["lo"], pr["lo"]), np.where(none, fb["hi"], pr["hi"])
            routed = score(tau, y, med, lo, hi)
            res["views"].setdefault(name, {})[vn] = dict(raw=raw, routed=routed, frac_fallback=float(none.mean()))
            if vn == "M07-none":
                pop_sd = float(np.std([D.T[u]["endpoint"] for u in fit], ddof=1))
                res["sig"].setdefault("M07", {})[name] = dict(
                    raw_vs_pop_rel=float(np.mean(np.abs(pr["med"] - fb["med"]) / np.maximum(fb["med"], 1.0))),
                    routed_vs_pop_rel=float(np.mean(np.abs(med - fb["med"]) / np.maximum(fb["med"], 1.0))),
                    raw_endpoint_sd_ratio=float(np.mean((pr["hi"] - pr["lo"]) / 3.29) / pop_sd),
                    routed_endpoint_sd_ratio=float(np.mean((hi - lo) / 3.29) / pop_sd))
            if vn == "M16-duplicates":
                base = res["views"][name]["M00"]["raw"]["mae"]
                res["sig"].setdefault("M16_invariant", {})[name] = bool(abs(raw["mae"] - base) < 1e-9)
    # ---------------- export (section 2.3) for the two mechanism arms and the stored comparator, natural view
    for name in (() if light else ("D05-statefree", "D06-hmm[ct]")):
        pr = preds[name][0][1]
        var = EXPERTS[name][2]
        th = res["sig"][name]["theta2"]
        res["export"][name] = dict(
            med=pr["med"].tolist(), mean=pr["mean"].tolist(), lo=pr["lo"].tolist(), hi=pr["hi"].tolist(),
            risk300=pr["risk300"].tolist(), risk600=pr["risk600"].tolist(),
            alarm=[bool(x) for x in (pr["risk600"] > th)],
            wear_loc=rows[val]["desc"][:, 0].tolist(), wear_scale=rows[val]["desc"][:, 1].tolist(),
            rate=rows[val]["desc"][:, 2].tolist(), rate_sd=rows[val]["desc"][:, 3].tolist(),
            age=(rows[val]["desc"][:, 7] * 1000).tolist(),
            states=(rows[val][f"pi[{var}]"].tolist() if var else None), support=rows[val]["n_vis"].tolist(),
            fallback=["none" if n_ > 0 else "population" for n_ in rows[val]["n_vis"]])
    res["export_idx"] = idx.tolist()
    res["wear_mae"] = wm
    return res


def run(cfg, workers):
    D = Data()
    rots = D.rotations()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(cfg,)) as ex:
        res = []
        for x in ex.map(rotation, rots):
            res.append(x)
            a = x["arms"]
            print(f"fold {x['k']} inner{x['r']} {x['val']}: SF {np.mean([m['mae'] for m in a['D05-statefree']]):.0f} "
                  f"HMM {np.mean([m['mae'] for m in a['D06-hmm[ct]']]):.0f} A1rwWF {a['A1rwWF'][0]['mae']:.0f}", flush=True)
    arms = list(res[0]["arms"])
    # seed scores averaged within each instance, then within tool, then equal-tool (Chapter 9.1)
    def avg(ms):
        out = {}
        for kk, v in ms[0].items():
            if isinstance(v, (int, float)):
                out[kk] = float(np.mean([m[kk] for m in ms]))
            elif isinstance(v, dict):
                out[kk] = {q: float(np.mean([m[kk][q] for m in ms if m[kk].get(q) is not None]))
                           for q in v if v[q] is not None}
        return out
    pts = {a: per_tool([(x["val"], avg(x["arms"][a])) for x in res]) for a in arms}
    summ = {a: equal_tool(pts[a]) for a in arms}
    seed_spread = {a: float(np.mean([np.std([m["mae"] for m in x["arms"][a]]) for x in res])) for a in arms}
    best_d = min((a for a in arms if a.startswith("D")), key=lambda a: summ[a]["mae"])
    primary = {"finalist_vs_A1rwWF": paired(pts[best_d], pts["A1rwWF"]),
               "finalist_vs_A1rwWF+M3": paired(pts[best_d], pts["A1rwWF+M3"]),
               "mechanism_hmm_vs_statefree": paired(pts["D06-hmm[ct]"], pts["D05-statefree"]),
               "finalist_vs_elapsed": paired(pts[best_d], pts["elapsed"])}
    primary_holm = holm({k_: v["signflip_p"] for k_, v in primary.items()})
    mech_nll = paired(pts["D06-hmm[ct]"], pts["D05-statefree"], key="nll")
    hmm_ll = {}
    for var in ("ct", "fixed", "statefree_line"):
        hmm_ll[var] = equal_tool(per_tool([(x["val"], {"ll": x["hmm"][var]["val_pred_loglik_per_obs"]}) for x in res
                                           if x["hmm"][var]["val_pred_loglik_per_obs"] is not None]))["ll"]
    light = cfg.get("light", False)
    view_names = [] if light else list(res[0]["views"]["D05-statefree"])
    vsum = {}
    for name in (() if light else STRESSED):
        vsum[name] = {}
        for vn in view_names:
            for mode in ("raw", "routed"):
                pt = per_tool([(x["val"], x["views"][name][vn][mode]) for x in res])
                vsum[name].setdefault(vn, {})[mode] = equal_tool(pt)
    alarms = {}
    for name in ([] if light else list(res[0]["alarms"])):
        for pol in ("two", "one"):
            c = {}
            for x in res:
                c[x["alarms"][name][pol]] = c.get(x["alarms"][name][pol], 0) + 1
            alarms.setdefault(name, {})[pol] = c
    sig = {} if light else {"M07": {n: {kk: float(np.mean([x["sig"]["M07"][n][kk] for x in res])) for kk in res[0]["sig"]["M07"][n]}
                   for n in STRESSED},
           "M16_invariant": {n: bool(all(x["sig"]["M16_invariant"][n] for x in res)) for n in STRESSED},
           "dev": {n: {kk: [x["sig"][n][kk] for x in res] for kk in res[0]["sig"][n]} for n in FILTERED}}
    out = dict(cfg=cfg, summary=summ, per_tool=pts, seed_spread=seed_spread, finalist=best_d, primary=primary,
               primary_holm=primary_holm, mechanism_nll=mech_nll, hmm_val_pred_loglik=hmm_ll, views=vsum, alarms=alarms,
               signature=sig, hmm_entropy={v: float(np.mean([x["hmm"][v]["occupancy_entropy"] for x in res]))
                                           for v in ("ct", "fixed")},
               rotations=[{kk: v for kk, v in x.items() if kk not in ("export",)} for x in res])
    tag = cfg.get("tag", "screen")
    OUT.mkdir(exist_ok=True)
    (OUT / f"stage_b_{tag}.json").write_text(json.dumps(out, indent=1, default=float))
    exp = OUT / f"predictions_{tag}.jsonl"
    exp.unlink(missing_ok=True)
    for x in res:
        for name, pr in x["export"].items():
            export_rows(name, x["k"], x["r"], x["val"], D, x["export_idx"], {kk: (np.array(v, dtype=object) if v is not None else None)
                                                                          for kk, v in pr.items()}, exp)
    return out


if __name__ == "__main__":
    a = sys.argv
    cfg = dict(readout=a[a.index("--readout") + 1] if "--readout" in a else "ridge",
               seeds=[int(s) for s in (a[a.index("--seeds") + 1] if "--seeds" in a else "0").split(",")],
               hmm_steps=int(a[a.index("--hmm-steps") + 1]) if "--hmm-steps" in a else 100,
               tag=a[a.index("--tag") + 1] if "--tag" in a else "screen", light="--light" in a)
    nw = int(a[a.index("--workers") + 1]) if "--workers" in a else 2
    o = run(cfg, nw)
    print("\nfinalist:", o["finalist"])
    for name, s in sorted(o["summary"].items(), key=lambda kv: kv[1]["mae"]):
        print(f"  {name:32s} MAE {s['mae']:.0f} bias {s['bias']:+.0f} cov {s.get('cov90', float('nan')):.2f} "
              f"nll {s.get('nll', float('nan')):.2f} | last600 {s['last600']['mae']:.0f} ({s['last600']['bias']:+.0f})")
    print("primary (Holm):", {k_: round(v, 3) for k_, v in o["primary_holm"].items()})
    print("HMM predictive loglik/obs:", o["hmm_val_pred_loglik"], "entropy", o["hmm_entropy"])
    if not cfg["light"]:
        print("alarms:", o["alarms"])
        print("M07 signature:", o["signature"]["M07"], "M16 invariant:", o["signature"]["M16_invariant"])
