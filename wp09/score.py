"""WP09 locked scoring (configs/wp09.json). Test labels are read only after a reviewer unlock.

  python -B -m wp09.score --scope inner   # out-of-fold inner predictions; no unlock needed
  python -B -m wp09.score --scope test    # requires configs/wp09-unlock.json naming the freeze sha256
"""

import argparse
import json
import math

import numpy as np

from wp01.acquire import sha, write_json
from wp02.data import CLOCK, ROOT, Release, load_series
from wp02.probes import fit_probe
from . import paths
from .train import P, result_path

UNLOCK = ROOT / "configs/wp09-unlock.json"
REPORT = ROOT / "artifacts/wp09/score"
ALPHA = 0.10


def unlocked():
    if not P.get("seal_test", True):
        return {"unsealed": "configs/wp09.json seal_test=false (user instruction 2026-11-28); no unlock required"}
    if not UNLOCK.exists():
        raise SystemExit("LOCKED: configs/wp09-unlock.json is absent (needs a fresh reviewer after freeze).")
    u = json.loads(UNLOCK.read_bytes())
    if u.get("freeze_sha256") != sha(paths.FREEZE) or not u.get("reviewer"):
        raise SystemExit("LOCKED: unlock record does not name the current freeze or a reviewer.")
    return u


def nll(y, gamma, mu, sd):
    z = (np.log(y / 100)[:, None] - mu) / sd
    logp = np.log(np.maximum(gamma, 1e-300)) - np.log(sd) - 0.5 * z**2 - 0.5 * math.log(2 * math.pi) - np.log(y / 100)[:, None]
    m = logp.max(1, keepdims=True)
    return -(m[:, 0] + np.log(np.exp(logp - m).sum(1))) + math.log(100)


def tool_metrics(p, y, scale, thresholds):
    from wp07_repair.warning import rates

    a = {k: np.asarray(p[k], float) for k in ("mean", "passage", "lo", "median", "hi")}
    e = a["mean"] - y
    c = np.log(a["median"])
    lo_c, hi_c = np.exp(c - scale * (c - np.log(a["lo"]))), np.exp(c + scale * (np.log(a["hi"]) - c))
    near = y <= P["near_end_s"]
    out = dict(n=int(len(y)), mae_s=float(np.mean(abs(e))), passage_mae_s=float(np.mean(abs(a["passage"] - y))),
               rmse_s=float(np.sqrt(np.mean(e**2))), mse_s2=float(np.mean(e**2)), bias_s=float(np.mean(e)),
               near_end_mae_s=float(np.mean(abs(e[near]))) if near.any() else None,
               coverage90=float(np.mean((y >= a["lo"]) & (y <= a["hi"]))), width_s=float(np.mean(a["hi"] - a["lo"])),
               coverage90_cal=float(np.mean((y >= lo_c) & (y <= hi_c))), width_cal_s=float(np.mean(hi_c - lo_c)),
               interval_score_s=float(np.mean((a["hi"] - a["lo"]) + 2 / ALPHA * np.maximum(a["lo"] - y, 0)
                                              + 2 / ALPHA * np.maximum(y - a["hi"], 0))))
    if "gamma" in p:
        out["nll"] = float(np.mean(nll(y, np.asarray(p["gamma"]), np.asarray(p["mu"]), np.asarray(p["sd"]))))
    for k in ("ctmc", "neural"):
        if k in p and thresholds.get(k) is not None and (y <= 300).any() and (y > 300).any():
            r = rates(y, np.asarray(p[k]), thresholds[k])
            out[f"warning_{k}"] = dict(recall=r["recall"], fpr=r["fpr"])
    return out


def root_mean_tool_mse(tool_mse):
    """Contract 18.5 RMSE: the root of the equal-tool mean of per-tool MSE (not the mean of tool RMSEs)."""
    return float(np.sqrt(np.mean(list(tool_mse))))


def bag_arm(arch):
    return f"{arch}+bag"


def boot(d):
    d = np.asarray(d, float)
    idx = np.random.default_rng(0).integers(len(d), size=(2000, len(d)))
    return dict(mean_s=float(d.mean()), ci95_s=np.quantile(d[idx].mean(1), [0.025, 0.975]).tolist(),
                improved=int((d < 0).sum()), tools=len(d))


def labels_for(ds, units):
    rel = Release()
    raw = rel.read(f"{ds}/{CLOCK[ds]}/targets.json")
    series = load_series(paths.descriptor_cache() / ds, units)
    by = {str(e): u for u in units for e in series[u].ids}
    y = {r["event_id"]: r["rul_s"] for r in raw["landmarks"] if r["event_id"] in by and r["rul_valid"] and r["rul_s"] > 0}
    tails = {r["tool"]: r for r in raw["tails"] if r["tool"] in units}
    return y, tails, series


def baselines(ds, k, test):
    """Constant, elapsed-life and ridge controls fitted on fold k's outer-training tools only."""
    fold = Release().read(f"{ds}/folds.json")[k]
    y_tr, tails, s_tr = labels_for(ds, fold["train"])
    s_te = load_series(paths.descriptor_cache() / ds, test)  # inputs only; no test labels here
    lab = {u: {str(e): y_tr[str(e)] for e in s_tr[u].ids if str(e) in y_tr} for u in fold["train"]}
    mean_rul = float(np.mean([np.mean(list(v.values())) for v in lab.values()]))
    life = float(np.mean([tails[u]["endpoint_s"] for u in fold["train"]]))
    out = {}
    for u in test:
        s = s_te[u]
        ev = [str(e) for e in s.ids]
        rec = dict(constant=dict(zip(ev, np.full(len(ev), mean_rul))),
                   elapsed_life=dict(zip(ev, np.maximum(0, life - s.tau))))
        out[u] = rec
    for arm in ("usage_context", "usage_abs", "usage_rel"):
        m = fit_probe({u: s_tr[u] for u in fold["train"]}, lab, arm, 0.1)
        for u in test:
            out[u][f"ridge_{arm}"] = dict(zip([str(e) for e in s_te[u].ids], np.maximum(0, 100 * m.predict(s_te[u]))))
    return out


def g2(rows, ds, y, series):
    """Section 19 diagnostic/target_exposed: scalar log-bias from operations 1-10, queries from 13."""
    out, unscorable = {}, set()
    for r in (r for r in rows if r["dataset"] == ds):
        for u, vs in r["predictions"].items():
            p = vs["physical/natural"]
            op = dict(zip(map(str, series[u].ids), series[u].operation))
            sup = [i for i, e in enumerate(p["events"]) if e in y and op.get(e, 99) <= 10 and p["mean"][i] > 0]
            qry = [i for i, e in enumerate(p["events"]) if e in y and op.get(e, 0) >= 13]
            if not sup or not qry:
                unscorable.add(u)
                continue
            b = sum(math.log(y[p["events"][i]] / p["mean"][i]) for i in sup) / len(sup)  # plain mean, as registered
            strict = float(np.mean([abs(p["mean"][i] - y[p["events"][i]]) for i in qry]))
            exposed = float(np.mean([abs(p["mean"][i] * math.exp(b) - y[p["events"][i]]) for i in qry]))
            out.setdefault(r["architecture"], {}).setdefault(u, []).append((strict, exposed))
    return {"namespace": "diagnostic/target_exposed (never averaged with strict results)",
            "unscorable_tools": sorted(unscorable),
            **{a: dict(strict_query_mae_s=float(np.mean([np.mean([x[0] for x in v]) for v in d.values()])),
                       g2_query_mae_s=float(np.mean([np.mean([x[1] for x in v]) for v in d.values()])), tools=len(d))
               for a, d in out.items()}}


def collect(scope):
    rows = []
    for ds in paths.run_datasets():
        for k in P["outer_folds"]:
            for arch in P["architectures"]:
                for seed in P["seeds"]:
                    roles = ["refit"] if scope == "test" else [f"inner{r}" for r in range(4)]
                    for role in roles:
                        path = result_path(ds, k, arch, seed, role)
                        if path.exists():
                            rows.append(json.loads(path.read_bytes()))
    return rows


def inner_selection(inner_rows):
    """Seed-averaged equal-tool inner OOF MAE per (ds, fold, arch); no test label involved."""
    acc = {}
    for r in inner_rows:
        for u, v in r["predictions"].items():
            p = v["physical/natural"]
            keep = [i for i, y in enumerate(p["y"]) if y is not None and y > 0]
            if not keep:
                continue
            mae = float(np.mean([abs(p["mean"][i] - p["y"][i]) for i in keep]))
            acc.setdefault((r["dataset"], r["fold"], r["architecture"]), {}).setdefault(r["seed"], []).append(mae)
    mae = {key: float(np.mean([np.mean(v) for v in seeds.values()])) for key, seeds in acc.items()}
    selected = {}
    for (ds, k, arch), v in mae.items():
        if (ds, k) not in selected or v < mae[(ds, k, selected[(ds, k)])]:
            selected[(ds, k)] = arch
    return mae, selected


def score(scope, allow_incomplete=False):
    freeze_now = sha(paths.FREEZE) if paths.FREEZE.exists() else None
    inner = [r for r in collect("inner") if r.get("freeze_sha256") == freeze_now]  # current freeze only
    oof_mae, selected = inner_selection(inner) if inner else ({}, {})
    if scope == "inner":
        out = {f"{ds}/fold{k}/{a}": v for (ds, k, a), v in oof_mae.items()}
        write_json(REPORT / "inner.json", dict(scope="inner out-of-fold", mae_s=out,
                                               selected={f"{d}/fold{k}": a for (d, k), a in selected.items()}))
        return out
    unlock = unlocked()
    rows = collect("test")
    from .jobs import configs

    expected = len(configs())
    if len(rows) != expected and not allow_incomplete:
        raise SystemExit(f"INCOMPLETE: {len(rows)}/{expected} refits; score only the complete set "
                         "(or pass --allow-incomplete for a labelled partial report)")
    freeze = sha(paths.FREEZE)
    if any(r.get("freeze_sha256") != freeze for r in rows + inner):
        raise SystemExit("Results from another freeze are present; score one freeze only")
    result = dict(scope="test", unlock=unlock, freeze_sha256=freeze, datasets={}, complete=len(rows) == expected,
                  refits=len(rows),
                  selected={f"{d}/fold{k}": a for (d, k), a in selected.items()},
                  environments=sorted({json.dumps(r.get("environment"), sort_keys=True) for r in rows}))
    for ds in paths.run_datasets():
        folds = Release().read(f"{ds}/folds.json")
        tools = sorted(u for f in folds for u in f["test"])
        y, _, series = labels_for(ds, tools)
        per = {}  # arm -> seed -> tool -> metrics
        views = {}
        no_label = set()
        for r in (r for r in rows if r["dataset"] == ds):
            cal = r["calibration"]
            arms = [r["architecture"]] + (["selected"] if selected.get((ds, r["fold"])) == r["architecture"] else [])
            # refit (primary) and, when present, the registered equal-weight bag of the 5 fits (secondary):
            # uncalibrated (scale 1) and without warning thresholds (configs/wp09.json 'ensemble')
            sources = [(r["predictions"], arms, cal["interval_scale"], cal["thresholds"])]
            if "predictions" in r.get("ensemble", {}):  # a failed bag holds only {"error": ...}
                sources.append((r["ensemble"]["predictions"], [bag_arm(r["architecture"])], 1.0, {}))
            for predictions, arms_, scale, thresholds in sources:
                for u, vs in predictions.items():
                    p = vs["physical/natural"]
                    keep = [i for i, e in enumerate(p["events"]) if e in y]
                    if not keep:
                        no_label.add(u)
                        continue
                    pk = {k2: [v[i] for i in keep] for k2, v in p.items() if isinstance(v, list) and len(v) == len(p["events"])}
                    yy = np.array([y[p["events"][i]] for i in keep])
                    m = tool_metrics(pk, yy, scale, thresholds)
                    for arm in arms_:
                        per.setdefault(arm, {}).setdefault(r["seed"], {})[u] = m
                    for name, v in vs.items():
                        keep_v = [i for i, e in enumerate(v["events"]) if e in y]
                        if keep_v:
                            err = np.mean([abs(v["mean"][i] - y[v["events"][i]]) for i in keep_v])
                            views.setdefault(arms_[0], {}).setdefault(name, {}).setdefault(u, []).append(float(err))
        controls = {}
        for k, f in enumerate(folds):
            for u, arms in baselines(ds, k, f["test"]).items():
                for arm, pred in arms.items():
                    ev = [e for e in pred if e in y]
                    controls.setdefault(arm, {})[u] = float(np.mean([abs(pred[e] - y[e]) for e in ev]))
        seed_avg = {arm: {u: float(np.mean([per[arm][s][u]["mae_s"] for s in per[arm] if u in per[arm][s]]))
                          for u in tools if all(u in per[arm][s] for s in per[arm])} for arm in per}
        def tool_mean_one(arm, u, key):
            return float(np.mean([per[arm][s][u][key] for s in per[arm]]))  # seed average within the tool

        def tool_mean(arm, getter):
            # seed-average per tool, then equal-tool mean over the SAME tool set as the MAE
            vals = []
            for u in seed_avg[arm]:
                xs = [getter(per[arm][s][u]) for s in per[arm]]
                xs = [x for x in xs if x is not None]
                if xs:
                    vals.append(float(np.mean(xs)))
            return float(np.mean(vals)) if vals else None

        metrics = ("passage_mae_s", "near_end_mae_s", "nll", "coverage90", "width_s",
                   "coverage90_cal", "width_cal_s", "interval_score_s")
        summary = {arm: dict(
            equal_tool_mae_s=float(np.mean(list(v.values()))) if v else None, tools=len(v),
            per_seed_mae_s={s: float(np.mean([per[arm][s][u]["mae_s"] for u in v])) for s in per[arm]},
            # contract 18.5: RMSE = root of the mean tool MSE (not the mean of tool RMSEs)
            rmse_s=root_mean_tool_mse([tool_mean_one(arm, u, "mse_s2") for u in v]),
            **{m_: tool_mean(arm, lambda m, m_=m_: m.get(m_)) for m_ in metrics},
            **{f"warning_{k}_{q}": tool_mean(arm, lambda m, k=k, q=q: m.get(f"warning_{k}", {}).get(q))
               for k in ("ctmc", "neural") for q in ("recall", "fpr")})
            for arm, v in seed_avg.items()}
        summary.update({arm: dict(equal_tool_mae_s=float(np.mean(list(v.values())))) for arm, v in controls.items()})
        paired = {}
        for arm, v in seed_avg.items():
            common = sorted(set(v) & set(controls["elapsed_life"]))
            paired[f"{arm}-minus-elapsed_life"] = boot([v[u] - controls["elapsed_life"][u] for u in common])
        pairs = [("A1", "A0"), ("A2", "A1"), ("A2", "A0"), ("A1c", "A1"), ("A1r", "A1")]
        pairs += [(bag_arm(a), a) for a in P["architectures"]]  # registered: bag vs its own refit
        for a, b in pairs:
            if a in seed_avg and b in seed_avg:
                common = sorted(set(seed_avg[a]) & set(seed_avg[b]))
                paired[f"{a}-minus-{b}"] = boot([seed_avg[a][u] - seed_avg[b][u] for u in common])
        outage = {arch: {name: float(np.mean([np.mean(x) for x in d.values()])) for name, d in vs.items()}
                  for arch, vs in views.items()}
        # contract 8: record the worst-pattern error separately
        worst = {arch: dict(view=max(v, key=v.get), mae_s=max(v.values())) for arch, v in outage.items() if v}
        result["datasets"][ds] = dict(tools=tools, summary=summary, paired=paired, per_tool_seed_avg=seed_avg,
                                      controls=controls, per_seed=per, outage_mae_s=outage, worst_view=worst,
                                      tools_without_positive_labels=sorted(no_label),
                                      target_exposed=g2(rows, ds, y, series))
    write_json(REPORT / "test.json", result)
    return result


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--scope", choices=("inner", "test"), required=True)
    a.add_argument("--allow-incomplete", action="store_true")
    x = a.parse_args()
    r = score(x.scope, x.allow_incomplete)
    if x.scope == "test":
        for ds, v in r["datasets"].items():
            print("==", ds)
            for arm, s in v["summary"].items():
                print(f"  {arm:22s} MAE {s['equal_tool_mae_s']:.1f}")
    else:
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
