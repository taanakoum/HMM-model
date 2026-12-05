#!/usr/bin/env python3
"""Decide whether a candidate run beats a reference run (stdlib only; runs on the login node).

Unit of evidence: the physical tool. Inner out-of-fold metrics are averaged per tool over its
occurrences (folds/rotations/seeds), then paired candidate-minus-reference per tool, then an
equal-tool mean with a tool bootstrap (2000 resamples, seed 0, as wp09.score does).

Verdict (thresholds from .rca/calibration.json, else rca.config.json `metrics`):
  IMPROVED      mean delta <= -MDE, share of tools improved >= min_tools_improved_frac, no guardrail broken,
                no failed fits in the candidate
  REGRESSED     mean delta >= +MDE, or a guardrail broken while the primary did not improve by MDE
  INCONCLUSIVE  everything else (do not accept; either more seeds once, or reject and revert)

  python3 tools/rca/compare.py --cand RUN --ref RUN [--json]
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rca_common as C  # noqa: E402

HIGHER_IS_BETTER = {"coverage90", "skill_vs_elapsed"}


def load_metrics(run_id):
    m = C.load_json(C.run_dir_meta(run_id) / "metrics.json")
    meta = C.run_meta(run_id)
    if not m or not meta:
        raise SystemExit(f"{run_id}: no harvested metrics (.rca/runs/{run_id}/metrics.json); run tools/rca/monitor.py")
    return m, meta


def boot_ci(d, n=2000, seed=0):
    rng = random.Random(seed)
    k = len(d)
    means = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return [means[int(0.025 * n)], means[int(0.975 * n) - 1]]


def thresholds():
    cfg = C.config()["metrics"]
    cal = C.load_json(C.rca_dir() / "calibration.json") or {}
    return dict(mde=float(cal.get("mde_s", cfg["mde_s"])), frac=float(cfg["min_tools_improved_frac"]),
                guard=cfg["guardrails"], nboot=int(cfg.get("bootstrap", 2000)), cal_status=cal.get("status"))


def integrity(mc, metc, label):
    """Hard failures: never traded off against accuracy."""
    bad = []
    ig = mc.get("integrity") or {}
    if not ig.get("leakage_ok", False):
        bad.append(f"{label}: split/scope leakage {ig.get('leakage_violations', ['unknown'])[:3]}")
    cp = (ig.get("causality_probe") or {}).get("status")
    if cp == "LEAK":
        bad.append(f"{label}: causality probe found future information in past forecasts {ig.get('causality_failures', [])[:2]}")
    elif cp != "ok":
        bad.append(f"{label}: causality probe not ok ({cp}); fix the probe/harvest before deciding")
    tj = ig.get("tests_job")
    if not (tj == "COMPLETED" or str(tj).startswith("SKIPPED")):
        bad.append(f"{label}: test job {mc.get('tests')} (the full test suite must pass)")
    cc = (mc.get("crosscheck") or {}).get("status")
    if cc == "MISMATCH":
        bad.append(f"{label}: metrics disagree with wp09.score ({mc['crosscheck']})")
    return bad


def compatible(mc, mr, metc, metr):
    probs = []
    sc, sr = mc.get("scope", {}), mr.get("scope", {})
    for k in ("dataset", "folds", "seeds", "roles"):
        if sc.get(k) != sr.get(k):
            probs.append(f"scope.{k} differs: {sc.get(k)} vs {sr.get(k)}")
    dc, dr = set(mc.get("devices", [])), set(mr.get("devices", []))
    if {d.split(":")[0] for d in dc} != {d.split(":")[0] for d in dr}:
        probs.append(f"devices differ: {sorted(dc)} vs {sorted(dr)} (never compare CPU with GPU fits)")
    gc, gr = metc.get("gpu_names"), metr.get("gpu_names")
    if gc and gr and set(gc) != set(gr):
        probs.append(f"GPU models differ: {gc} vs {gr} (numerics differ; rerun the reference on the same partition)")
    return probs


def compare(cand, ref):
    mc, metc = load_metrics(cand)
    mr, metr = load_metrics(ref)
    th = thresholds()
    probs = compatible(mc, mr, metc, metr)
    for arch in set(mc.get("per_tool", {})) & set(mr.get("per_tool", {})):
        if set(mc["per_tool"][arch]) != set(mr["per_tool"][arch]):
            probs.append(f"{arch}: different tool sets {sorted(set(mc['per_tool'][arch]) ^ set(mr['per_tool'][arch]))} "
                         "(every tool must be scored in both runs; dropping hard tools is forbidden)")
    hard = integrity(mc, metc, "candidate")
    import guard_tests
    try:
        gv = guard_tests.check(metr["commit"], metc["commit"]) if metr.get("commit") != metc.get("commit") else []
    except Exception as e:  # noqa: BLE001
        gv = [f"guard_tests could not run: {e}"]
    hard += [f"integrity: {x}" for x in gv]
    if hard:
        out = dict(cand=cand, ref=ref, thresholds=th, problems=probs + hard, archs={}, t=C.now(),
                   verdict="INVALID", summary="integrity failure (leakage, failing tests, or easier tests/evaluation): "
                   + "; ".join(hard[:4]), lines=hard + probs)
        return out
    out = dict(cand=cand, ref=ref, thresholds=th, problems=probs, archs={}, lines=[], t=C.now())
    if probs:
        out.update(verdict="INVALID", summary="runs are not comparable: " + "; ".join(probs))
        out["lines"] = probs
        return out
    verdicts = []
    for arch in sorted(set(mc["per_tool"]) & set(mr["per_tool"])):
        pc, pr = mc["per_tool"][arch], mr["per_tool"][arch]
        tools = sorted(set(pc) & set(pr))
        if not tools:
            continue
        res = dict(tools=len(tools), metrics={})
        for key in ["mae_s", "passage_mae_s", "near_end_mae_s", "nll", "coverage90", "interval_score_s", "rmse_s",
                    "skill_vs_elapsed", "view_mae_mean_s", "worst_view_mae_s"]:
            d = [pc[u][key] - pr[u][key] for u in tools if pc[u].get(key) is not None and pr[u].get(key) is not None]
            if not d:
                continue
            ci = boot_ci(d, th["nboot"])
            better = [x for x in d if (x > 0 if key in HIGHER_IS_BETTER else x < 0)]
            res["metrics"][key] = dict(mean_delta=sum(d) / len(d), ci95=ci, tools_better=len(better), n=len(d),
                                       cand=mc["summary"][arch].get(key), ref=mr["summary"][arch].get(key))
        gc = (mc["summary"][arch].get("generalization_ratio"), mr["summary"][arch].get("generalization_ratio"))
        p = res["metrics"].get("mae_s")
        broken = []
        g = th["guard"]
        for key in ("passage_mae_s", "near_end_mae_s", "nll", "view_mae_mean_s", "worst_view_mae_s"):
            m = res["metrics"].get(key)
            if m and m["ref"]:
                rel = m["mean_delta"] / abs(m["ref"])
                if rel > g.get(key, 1e9):
                    broken.append(f"{key} worse by {100 * rel:.1f}% (> {100 * g[key]:.0f}%)")
        cov = res["metrics"].get("coverage90")
        if cov and -cov["mean_delta"] > g.get("coverage90_abs_drop", 1):
            broken.append(f"coverage90 dropped by {-cov['mean_delta']:.3f} (> {g['coverage90_abs_drop']})")
        if gc[0] is not None and gc[1]:
            rel = (gc[0] - gc[1]) / gc[1]
            res["generalization_ratio"] = dict(cand=gc[0], ref=gc[1], rel_change=rel)
            if rel > g.get("generalization_ratio", 1e9):
                broken.append(f"generalization ratio up {100 * rel:.0f}% ({gc[1]:.2f} -> {gc[0]:.2f})")
        failed = metc.get("fits_failed", 0)
        if p is None:
            v = "INCONCLUSIVE"
        elif p["mean_delta"] <= -th["mde"] and p["tools_better"] / p["n"] >= th["frac"] and not broken and not failed:
            v = "IMPROVED"
        elif p["mean_delta"] >= th["mde"] or (broken and p["mean_delta"] > -th["mde"]):
            v = "REGRESSED"
        else:
            v = "INCONCLUSIVE"
        jc, jr = mc["summary"][arch].get("objective_J"), mr["summary"][arch].get("objective_J")
        if v == "IMPROVED" and jc is not None and jr is not None and jc > jr:
            v = "INCONCLUSIVE"
            broken.append(f"composite objective J worse ({jr:.1f} -> {jc:.1f}): accuracy bought with fragility")
        res.update(verdict=v, guardrails_broken=broken, candidate_failed_fits=failed, objective_J=dict(cand=jc, ref=jr))
        out["archs"][arch] = res
        verdicts.append(v)
        if p:
            out["lines"].append(
                f"{arch}: MAE {p['ref']:.1f} -> {p['cand']:.1f} s (paired delta {p['mean_delta']:+.1f} s, CI95 "
                f"[{p['ci95'][0]:+.1f}, {p['ci95'][1]:+.1f}], better on {p['tools_better']}/{p['n']} tools; MDE "
                f"{th['mde']:.1f} s) -> {v}" + (f"; guardrails: {'; '.join(broken)}" if broken else "")
                + (f"; {failed} failed fits" if failed else ""))
        if jc is not None and jr is not None:
            out["lines"].append(f"  objective J (MAE + robustness/memorisation/calibration penalties): {jr:.1f} -> {jc:.1f}")
        for key in ("passage_mae_s", "skill_vs_elapsed", "coverage90", "nll", "near_end_mae_s", "view_mae_mean_s",
                    "worst_view_mae_s"):
            m = res["metrics"].get(key)
            if m:
                out["lines"].append(f"  {key}: {m['ref']} -> {m['cand']} (delta {m['mean_delta']:+.4g}, "
                                    f"better on {m['tools_better']}/{m['n']})")
    if th.get("cal_status") and str(th["cal_status"]).startswith("STALE"):
        out["lines"].append("WARNING: proxy calibration is STALE; recalibrate before trusting proxy verdicts.")
    if not verdicts:
        out.update(verdict="INVALID", summary="no common architecture/tools between the runs")
    else:
        out["verdict"] = ("IMPROVED" if all(v == "IMPROVED" for v in verdicts) else
                          "REGRESSED" if any(v == "REGRESSED" for v in verdicts) else "INCONCLUSIVE")
        out["summary"] = f"{len(verdicts)} architecture(s): " + ", ".join(f"{a} {r['verdict']}" for a, r in out["archs"].items())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    r = compare(a.cand, a.ref)
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        print(f"verdict: {r['verdict']}  ({r['summary']})")
        for line in r["lines"]:
            print(line)


if __name__ == "__main__":
    main()
