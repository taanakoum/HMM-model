#!/usr/bin/env python3
"""Extract RCA metrics from a WP09 run directory (stdlib only; runs in the harvest job on Ruche).

Inner scope (default) -> rca_metrics.json. Reads ONLY inner fits (inner0..inner3), whose prediction tools are
inner validation tools of the outer-training set, so no outer-test label is touched. Per occurrence
(fold, arch, seed, role, tool) it computes the same per-tool quantities as wp09.score.tool_metrics with interval
scale 1 (raw intervals), plus the elapsed-life control (life_s - tau, life_s = the fit's mean training life),
outage-view robustness and the fit's health record (convergence, gradients, generalization ratio, HMM stage
progression, fusion, warnings).

Test scope (--test, milestones only) -> rca_test_metrics.json: a compact copy of artifacts/wp09/score/test.json
summaries and paired comparisons (written by wp09.score in the harvest job of FULL runs).

  python -B tools/rca/metrics.py --run-dir . --out rca_metrics.json [--crosscheck]
  python -B tools/rca/metrics.py --run-dir . --test --out rca_test_metrics.json
"""

import argparse
import json
import math
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

NEAR_END_S = 600.0
ALPHA = 0.10
INNER = ("inner0", "inner1", "inner2", "inner3")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def nll_point(y, gamma, mu, sd):
    z = [(math.log(y / 100) - m) / s for m, s in zip(mu, sd)]
    logp = [math.log(max(g, 1e-300)) - math.log(s) - 0.5 * zz * zz - 0.5 * math.log(2 * math.pi) - math.log(y / 100)
            for g, s, zz in zip(gamma, sd, z)]
    m = max(logp)
    return -(m + math.log(sum(math.exp(v - m) for v in logp))) + math.log(100)


def tool_metrics(p, keep, life):
    y = [p["y"][i] for i in keep]
    e = [p["mean"][i] - yy for i, yy in zip(keep, y)]
    near = [abs(ee) for ee, yy in zip(e, y) if yy <= NEAR_END_S]
    lo = [p["lo"][i] for i in keep]
    hi = [p["hi"][i] for i in keep]
    out = dict(n=len(y), mae_s=mean([abs(x) for x in e]),
               passage_mae_s=mean([abs(p["passage"][i] - yy) for i, yy in zip(keep, y)]),
               mse_s2=mean([x * x for x in e]), bias_s=mean(e),
               near_end_mae_s=mean(near) if near else None,
               coverage90=mean([1.0 if a <= yy <= b else 0.0 for a, b, yy in zip(lo, hi, y)]),
               width_s=mean([b - a for a, b in zip(lo, hi)]),
               interval_score_s=mean([(b - a) + 2 / ALPHA * max(a - yy, 0) + 2 / ALPHA * max(yy - b, 0)
                                      for a, b, yy in zip(lo, hi, y)]),
               elapsed_mae_s=mean([abs(max(0.0, life - p["tau_s"][i]) - yy) for i, yy in zip(keep, y)])
               if life is not None and "tau_s" in p else None)
    if all(k in p for k in ("gamma", "mu", "sd")) and p["gamma"]:
        out["nll"] = mean([nll_point(p["y"][i], p["gamma"][i], p["mu"][i], p["sd"][i]) for i in keep])
    return out


def view_mae(views, ylookup):
    """Mean absolute error per outage view, on events whose label is known from the natural view."""
    out = {}
    for name, v in views.items():
        errs = [abs(m - ylookup[e]) for e, m in zip(v.get("events", []), v.get("mean", [])) if e in ylookup]
        if errs:
            out[name] = mean(errs)
    return out


def kind_of(w):
    w = re.sub(r"tool \S+", "tool *", w.split(" (")[0])
    return re.sub(r"-?\d+(\.\d+)?(e-?\d+)?%?", "#", w)


OBJECTIVE = dict(w_view_mean=0.5, w_worst_view=0.25, gen_target=1.5, w_gen=0.10, w_cov=0.5, w_passage=0.25)


def objective(s, w=None):
    """Composite AutoML ranking objective in seconds (lower is better). Natural-view MAE plus penalties for
    modality fragility (mean and worst outage view above natural), memorisation (generalization ratio above
    target), miscalibration (|coverage90 - 0.90|) and a first-passage forecast worse than elapsed life.
    Integrity failures (leakage, weakened tests) are handled outside as INVALID, never traded off."""
    w = dict(OBJECTIVE, **(w or {}))
    mae = s.get("mae_s")
    if mae is None:
        return None
    j = mae
    if s.get("view_mae_mean_s") is not None:
        j += w["w_view_mean"] * max(0.0, s["view_mae_mean_s"] - mae)
    if s.get("worst_view_mae_s") is not None:
        j += w["w_worst_view"] * max(0.0, s["worst_view_mae_s"] - mae)
    if s.get("generalization_ratio") is not None:
        j += w["w_gen"] * mae * max(0.0, s["generalization_ratio"] - w["gen_target"])
    if s.get("coverage90") is not None:
        j += w["w_cov"] * mae * abs(s["coverage90"] - 0.90)
    if s.get("passage_mae_s") is not None and s.get("elapsed_mae_s") is not None:
        j += w["w_passage"] * max(0.0, s["passage_mae_s"] - s["elapsed_mae_s"])
    return j


_FOLDS = {}


def release_folds(run_dir, ds):
    if ds not in _FOLDS:
        try:
            rel = json.loads((run_dir / "artifacts/wp01/CURRENT.json").read_bytes())["release"]
            raw = json.loads((run_dir / f"artifacts/wp01/releases/{rel}/{ds}/folds.json").read_bytes())
            # owner 2026-12-09: a pinned folds overlay (configs/wp09.json release_overlay[ds]["folds.json"]) replaces
            # the release folds for the split audit, after its SHA-256 is verified
            spec = (json.loads((run_dir / "configs/wp09.json").read_bytes()).get("release_overlay") or {}).get(ds, {})
            if "folds.json" in spec:
                import hashlib
                path = run_dir / spec["folds.json"]["file"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != spec["folds.json"]["sha256"]:
                    raise ValueError(f"folds overlay {path} differs from its pinned SHA-256")
                raw = json.loads(path.read_bytes())
            _FOLDS[ds] = raw["content"] if isinstance(raw, dict) else raw  # wp02.data.Release.read returns "content"
        except (OSError, KeyError, ValueError):
            _FOLDS[ds] = None
    return _FOLDS[ds]


def scope_violations(r, run_dir):
    """Label-free split audit of one inner fit (all modalities share these scopes)."""
    out = []
    fit, mon, qry = set(r.get("fit_scope", [])), set(r.get("monitor_scope", [])), set(r.get("query_scope", []))
    if fit & qry:
        out.append(f"{r['task']}: fit tools also forecast {sorted(fit & qry)}")
    if mon & qry:
        out.append(f"{r['task']}: monitor tool also forecast {sorted(mon & qry)}")
    if fit & mon:
        out.append(f"{r['task']}: monitor tool also a fit tool {sorted(fit & mon)}")
    if r.get("support_scope"):
        out.append(f"{r['task']}: non-empty support_scope {r['support_scope']} in a strict fit")
    folds = release_folds(run_dir, r["dataset"])
    if folds:
        test = set(folds[r["fold"]]["test"])
        touched = (fit | mon | qry) & test
        if touched:
            out.append(f"{r['task']}: OUTER TEST tools inside an inner fit {sorted(touched)}")
        if not qry <= set(folds[r["fold"]]["train"]):
            out.append(f"{r['task']}: inner query tools outside the outer-training set")
    return out


def inner_metrics(run_dir, crosscheck=False):
    fits_dir = run_dir / "artifacts/wp09/fits"
    freeze = None
    fz = run_dir / "configs/wp09-freeze.json"
    if fz.exists():
        import hashlib
        freeze = hashlib.sha256(fz.read_bytes()).hexdigest()
    occ, health = [], defaultdict(lambda: defaultdict(list))
    warn_kinds, warn_fits = Counter(), {}
    devices, walls, scope = set(), [], defaultdict(set)
    other_freeze = 0
    leak = []
    for f in sorted(fits_dir.rglob("*.json")):
        if f.stem not in INNER:
            continue  # refits/studies hold outer-test labels: never read here
        r = json.loads(f.read_bytes())
        if freeze and r.get("freeze_sha256") != freeze:
            other_freeze += 1
            continue
        arch, k, seed, role, ds = r["architecture"], r["fold"], r["seed"], r["role"], r["dataset"]
        for key, v in (("dataset", ds), ("folds", k), ("seeds", seed), ("roles", role), ("archs", arch)):
            scope[key].add(v)
        devices.add(str(r.get("device", "cpu")))
        walls.append(r.get("wall_s"))
        life = r.get("life_s")
        leak.extend(scope_violations(r, run_dir))
        for u, vs in r["predictions"].items():
            p = vs["physical/natural"]
            keep = [i for i, y in enumerate(p.get("y") or []) if y is not None and y > 0]
            if not keep:
                continue
            m = tool_metrics(p, keep, life)
            yl = {p["events"][i]: p["y"][i] for i in keep}
            vm = view_mae({n: v for n, v in vs.items() if n != "physical/natural"}, yl)
            m["views"] = vm
            m["view_mae_mean_s"] = mean(list(vm.values())) if vm else None
            m["worst_view_mae_s"] = max(vm.values()) if vm else None
            m["worst_view"] = max(vm, key=vm.get) if vm else None
            if crosscheck:
                m["_p"] = (p, keep)
            occ.append(dict(arch=arch, fold=k, seed=seed, role=role, tool=u, **m))
        a = health[arch]
        d = r.get("diagnostics") or {}
        g = d.get("generalization") or {}
        if g.get("generalization_ratio") is not None:
            a["generalization_ratio"].append(g["generalization_ratio"])
            a["train_tool_mae_s"].append((g.get("train_tools") or {}).get("mae_s"))
            a["predict_tool_mae_s"].append((g.get("predict_tools") or {}).get("mae_s"))
        for u, h in (d.get("hmm") or {}).items():
            a["stage_time_corr"].append(h.get("stage_time_corr"))
            a["mean_top_state_prob"].append(h.get("mean_top_state_prob"))
            a["stage_advance"].append((h.get("stage_last") or 0) - (h.get("stage_first") or 0))
        fu = d.get("fusion") or {}
        for n, v in (fu.get("fresh_share") or {}).items():
            a[f"fresh_{n}"].append(v)
        for n, v in (fu.get("gate_weight_when_competing") or {}).items():
            a[f"gate_{n}"].append(v)
        if fu.get("active_events"):
            a["f1_interaction_rate"].append(fu.get("f1_interaction_events", 0) / fu["active_events"])
        ceil = r.get("ceilings") or {}
        for phase, h in (r.get("history") or {}).items():
            lim = ceil.get(phase)
            a[f"{phase}_best_epoch"].append(h.get("best_epoch"))
            a[f"{phase}_epochs_run"].append(h.get("epochs_run"))
            if lim:
                a[f"{phase}_hit_ceiling"].append(1.0 if h.get("best_epoch") == lim else 0.0)
            gn = (h.get("grad_norm") or {}).get("total") or []
            if gn:
                a[f"{phase}_grad_norm_median"].append(med(gn))
            cf = h.get("clipped_fraction") or []
            if cf:
                a[f"{phase}_clipped_share"].append(mean(cf))
            mon = h.get("monitor") or []
            if mon and min(mon) > 0:
                a[f"{phase}_monitor_rise_after_best"].append(mon[-1] / min(mon) - 1)
        ws = r.get("warnings") or []
        if ws:
            warn_fits[r["task"]] = ws
        for w in ws:
            warn_kinds[kind_of(w)] += 1

    # per tool: average over occurrences (folds x rotations x seeds), then equal-tool means
    per_tool, summary = {}, {}
    keys = ["mae_s", "passage_mae_s", "mse_s2", "bias_s", "near_end_mae_s", "coverage90", "width_s",
            "interval_score_s", "elapsed_mae_s", "nll", "view_mae_mean_s", "worst_view_mae_s"]
    for arch in sorted({o["arch"] for o in occ}):
        tools = defaultdict(list)
        for o in occ:
            if o["arch"] == arch:
                tools[o["tool"]].append(o)
        pt = {}
        for u, os_ in tools.items():
            rec = {k: mean([o.get(k) for o in os_]) for k in keys}
            rec["occurrences"] = len(os_)
            rec["rmse_s"] = math.sqrt(rec["mse_s2"]) if rec["mse_s2"] is not None else None
            rec["skill_vs_elapsed"] = (1 - rec["mae_s"] / rec["elapsed_mae_s"]) if rec["elapsed_mae_s"] else None
            pt[u] = rec
        per_tool[arch] = pt
        views = defaultdict(lambda: defaultdict(list))
        for u, os_ in tools.items():
            for o in os_:
                for vn, vv in (o.get("views") or {}).items():
                    views[vn][u].append(vv)
        view_tool = {vn: {u: mean(x) for u, x in d.items()} for vn, d in views.items()}
        for u, rec in pt.items():
            rec["view_mae"] = {vn: d[u] for vn, d in view_tool.items() if u in d}
        s = {k: mean([v[k] for v in pt.values()]) for k in keys}
        s["view_mae"] = {vn: mean(list(d.values())) for vn, d in sorted(view_tool.items())}
        s["rmse_s"] = math.sqrt(s["mse_s2"]) if s["mse_s2"] is not None else None  # contract 18.5
        s["skill_vs_elapsed"] = (1 - s["mae_s"] / s["elapsed_mae_s"]) if s["elapsed_mae_s"] else None
        s["tools"] = len(pt)
        s["tools_beating_elapsed"] = sum(1 for v in pt.values() if v["elapsed_mae_s"] and v["mae_s"] < v["elapsed_mae_s"])
        h = health[arch]
        s["generalization_ratio"] = med(h["generalization_ratio"])
        s["generalization_ratio_max"] = max(h["generalization_ratio"]) if h["generalization_ratio"] else None
        s["train_tool_mae_s"] = med(h["train_tool_mae_s"])
        s["generalization_gap_s"] = (s["mae_s"] - s["train_tool_mae_s"]) if s["train_tool_mae_s"] else None
        s["objective_J"] = objective(s)
        summary[arch] = s

    health_out = {a: {k: (med(v) if not k.endswith("hit_ceiling") else mean(v)) for k, v in d.items()}
                  for a, d in health.items()}
    out = dict(kind="rca inner metrics", run_dir=str(run_dir), freeze_sha256=freeze, other_freeze_fits=other_freeze,
               scope=dict(dataset=sorted(scope["dataset"])[0] if scope["dataset"] else None,
                          folds=sorted(scope["folds"]), seeds=sorted(scope["seeds"]), roles=sorted(scope["roles"]),
                          archs=sorted(scope["archs"])),
               devices=sorted(devices), integrity=dict(leakage_violations=leak, leakage_ok=not leak),
               summary=summary, per_tool=per_tool, health=health_out,
               warnings=dict(total=sum(warn_kinds.values()), fits_with_warnings=len(warn_fits),
                             by_kind=dict(warn_kinds.most_common()), per_fit=warn_fits),
               wall=dict(fits=len([w for w in walls if w]), median_s=med(walls), total_s=sum(w for w in walls if w)),
               occurrences=[{k: v for k, v in o.items() if k != "_p"} for o in occ])
    if crosscheck:
        out["crosscheck"] = cross(occ)
    return out


def cross(occ):
    """Agreement with the project's scorer (wp09.score.tool_metrics, scale 1, no thresholds) to 1e-9."""
    try:
        import numpy as np
        from wp09.score import tool_metrics as ref
    except Exception as e:  # noqa: BLE001
        return dict(status="skipped", reason=f"{type(e).__name__}: {e}")
    worst = 0.0
    for o in occ:
        p, keep = o["_p"]
        pk = {k: [p[k][i] for i in keep] for k in ("mean", "passage", "lo", "median", "hi")}
        for k in ("gamma", "mu", "sd"):
            if k in p:
                pk[k] = [p[k][i] for i in keep]
        r = ref(pk, np.array([p["y"][i] for i in keep]), 1.0, {})
        for k in ("mae_s", "passage_mae_s", "mse_s2", "coverage90", "interval_score_s", "nll"):
            if r.get(k) is not None and o.get(k) is not None:
                worst = max(worst, abs(r[k] - o[k]) / max(1.0, abs(r[k])))
    return dict(status="ok" if worst < 1e-9 else "MISMATCH", max_rel_diff=worst, occurrences=len(occ))


def test_metrics(run_dir):
    t = json.loads((run_dir / "artifacts/wp09/score/test.json").read_bytes())
    out = dict(kind="rca outer-test metrics (milestone only)", freeze_sha256=t.get("freeze_sha256"),
               complete=t.get("complete"), refits=t.get("refits"), selected=t.get("selected"), datasets={})
    for ds, v in t["datasets"].items():
        out["datasets"][ds] = dict(summary=v["summary"], paired=v["paired"], worst_view=v.get("worst_view"),
                                   per_tool_seed_avg=v.get("per_tool_seed_avg"),
                                   target_exposed=v.get("target_exposed"))
    rc = run_dir / "artifacts/wp09/score/recompute.json"
    if rc.exists():
        out["recompute"] = json.loads(rc.read_bytes())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=".")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--crosscheck", action="store_true")
    a = ap.parse_args()
    rd = Path(a.run_dir).resolve()
    if a.test:
        res = test_metrics(rd)
    else:
        import sys
        sys.path.insert(0, str(rd))
        res = inner_metrics(rd, a.crosscheck)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf8")
    if not a.test:
        for arch, s in res["summary"].items():
            print(f"{arch}: MAE {s['mae_s']:.1f} s, first-passage {s['passage_mae_s']:.1f} s, elapsed "
                  f"{s['elapsed_mae_s']:.1f} s, skill {s['skill_vs_elapsed']:.3f}, gen ratio {s['generalization_ratio']}, "
                  f"tools {s['tools']}")
        print("crosscheck:", res.get("crosscheck"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
