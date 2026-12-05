"""Independent recomputation of the headline WP09 test metrics (contract stage J).

Written separately from wp09.score: pure Python, its own label reader, its own event pairing and its
own architecture selection from the inner results. Checks completeness (every test tool x every
registered seed in configs/wp09.json for each architecture) and recomputes, per (dataset, arm: each architecture, its '+bag' ensemble, selected): seed-averaged
equal-tool MAE, RMSE (root of the equal-tool mean MSE), near-end MAE, NLL in seconds, raw and calibrated 90%
coverage, and 90% interval score.
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FITS = ROOT / "artifacts/wp09/fits"


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def log_density_s(y, gamma, mu, sd):
    """Log density in 1/s of a lognormal mixture on y/100 (written independently of wp09.score.nll)."""
    u = math.log(y / 100)
    terms = [math.log(max(g, 1e-300)) - math.log(s) - 0.5 * ((u - m) / s) ** 2 - 0.5 * math.log(2 * math.pi) - u
             for g, m, s in zip(gamma, mu, sd)]
    top = max(terms)
    return top + math.log(sum(math.exp(t - top) for t in terms)) - math.log(100)


def per_tool(p, truth, scale, near_end_s=600.0):
    idx = [i for i, e in enumerate(p["events"]) if e in truth]
    rows = [(p["mean"][i], p["lo"][i], p["median"][i], p["hi"][i], truth[p["events"][i]]) for i in idx]
    if not rows:
        return None
    near = [abs(m - y) for m, _, _, _, y in rows if y <= near_end_s]
    out = dict(mae=mean(abs(m - y) for m, _, _, _, y in rows),
               mse=mean((m - y) ** 2 for m, _, _, _, y in rows),
               near=mean(near) if near else None,
               nll=(mean(-log_density_s(truth[p["events"][i]], p["gamma"][i], p["mu"][i], p["sd"][i]) for i in idx)
                    if "gamma" in p else None),
               cov=mean(1.0 if lo <= y <= hi else 0.0 for _, lo, _, hi, y in rows),
               score=mean((hi - lo) + 20 * max(lo - y, 0) + 20 * max(y - hi, 0) for _, lo, _, hi, y in rows))
    cal = []
    for _, lo, med, hi, y in rows:
        c = math.log(med)
        a, b = math.exp(c - scale * (c - math.log(lo))), math.exp(c + scale * (math.log(hi) - c))
        cal.append(1.0 if a <= y <= b else 0.0)
    out["cov_cal"] = mean(cal)
    return out


def selection(ds):
    """Lowest seed-averaged equal-tool inner OOF MAE per fold (recomputed here)."""
    acc = {}
    for f in FITS.glob(f"{ds}/fold*/*/seed*/inner*.json"):
        r = json.loads(f.read_bytes())
        for views in r["predictions"].values():
            p = views["physical/natural"]
            e = [abs(m - y) for m, y in zip(p["mean"], p["y"]) if y is not None and y > 0]
            if e:
                acc.setdefault((r["fold"], r["architecture"]), {}).setdefault(r["seed"], []).append(mean(e))
    best = {}
    for (k, arch), seeds in acc.items():
        v = mean(mean(x) for x in seeds.values())
        if k not in best or v < best[k][1]:
            best[k] = (arch, v)
    return {k: a for k, (a, _) in best.items()}


def main():
    sys.path.insert(0, str(ROOT))
    from wp01.acquire import sha
    from wp02.data import CLOCK, Release
    from wp09 import paths

    protocol = json.loads((ROOT / "configs/wp09.json").read_bytes())
    n_seeds = len(protocol["seeds"])
    if protocol.get("seal_test", True):
        unlock = json.loads((ROOT / "configs/wp09-unlock.json").read_bytes())
        assert unlock["freeze_sha256"] == sha(paths.FREEZE), "unlock does not match freeze"
    score = json.loads((ROOT / "artifacts/wp09/score/test.json").read_bytes())
    rel = Release()
    worst, report, problems = 0.0, {}, []
    for ds in protocol.get("run_datasets", protocol["datasets"]):
        folds = rel.read(f"{ds}/folds.json")
        raw = rel.read(f"{ds}/{CLOCK[ds]}/targets.json")
        truth = {r["event_id"]: float(r["rul_s"]) for r in raw["landmarks"] if r["rul_valid"] and r["rul_s"] > 0}
        chosen = selection(ds)
        per = {}
        for f in sorted(FITS.glob(f"{ds}/fold*/*/seed*/refit.json")):
            r = json.loads(f.read_bytes())
            scale = r["calibration"]["interval_scale"]
            arms = [r["architecture"]] + (["selected"] if chosen.get(r["fold"]) == r["architecture"] else [])
            sources = [(r["predictions"], arms, scale)]
            if "predictions" in r.get("ensemble", {}):  # registered equal-weight bag of the 5 fits: uncalibrated (scale 1)
                sources.append((r["ensemble"]["predictions"], [r["architecture"] + "+bag"], 1.0))
            for predictions, arms_, scale_ in sources:
                for tool, views in predictions.items():
                    m = per_tool(views["physical/natural"], truth, scale_, protocol["near_end_s"])
                    if m is not None:
                        for arm in arms_:
                            per.setdefault(arm, {}).setdefault(tool, {})[r["seed"]] = m
        tools = sorted(u for f in folds for u in f["test"])
        report[ds] = {}
        for arch, spec in protocol["architectures"].items():
            registered = spec[2].get("datasets", protocol["datasets"]) if len(spec) > 2 else protocol["datasets"]
            if ds in registered and arch not in per:
                problems.append(f"{ds} {arch}: no refit results")
        for arm, by_tool in per.items():
            for u in tools:
                if arm != "selected" and len(by_tool.get(u, {})) != n_seeds:  # also every '+bag' arm
                    problems.append(f"{ds} {arm} {u}: {len(by_tool.get(u, {}))} seeds")
            def tool_avg(key):  # seed average within each tool, then equal-tool mean over tools that have it
                per_u = [[s[key] for s in by_tool[u].values() if s[key] is not None] for u in by_tool]
                per_u = [mean(x) for x in per_u if x]
                return mean(per_u) if per_u else None

            vals = {key: tool_avg(key) for key in ("mae", "cov", "cov_cal", "score", "near", "nll")}
            vals["rmse"] = math.sqrt(tool_avg("mse"))  # contract 18.5: root of the equal-tool mean MSE
            ref = score["datasets"][ds]["summary"][arm]
            pairs = dict(mae=ref["equal_tool_mae_s"], cov=ref["coverage90"], cov_cal=ref["coverage90_cal"],
                         score=ref["interval_score_s"], near=ref.get("near_end_mae_s"), nll=ref.get("nll"),
                         rmse=ref.get("rmse_s"))
            diffs = {}
            for key in vals:
                if (vals[key] is None) != (pairs[key] is None):
                    problems.append(f"{ds} {arm} {key}: recomputed {vals[key]} vs score {pairs[key]}")
                elif vals[key] is not None:
                    diffs[key] = abs(vals[key] - pairs[key]) / max(1.0, abs(vals[key]))
            worst = max([worst, *diffs.values()])
            report[ds][arm] = dict(recomputed=vals, score=pairs, relative_difference=diffs, tools=len(by_tool))
    ok = worst <= 1e-9 and not problems
    out = dict(independent=True, max_relative_difference=worst, completeness_problems=problems, agree=ok,
               datasets=report)
    (ROOT / "artifacts/wp09/score/recompute.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    print(json.dumps(out, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
