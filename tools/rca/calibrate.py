#!/usr/bin/env python3
"""Calibrate the proxy: smallest scope that still separates real improvements from noise (stdlib only).

Inputs (all harvested runs of the CALIBRATION_RUN iteration):
  --full RUN        the baseline FULL run: inner fits of all architectures (A0/A1/A1r/A2) and all folds
  --seed-runs RUN.. calib-seeds runs (A1, extra seeds); with the full run's seed 0 they give the noise floor
  --replay RUN      proxy-mode replay of the baseline commit: must reproduce the full run's inner fits

What it computes
  noise      seed sd of the equal-tool inner MAE (A1), per-tool paired seed differences
  folds      for every fold subset size m, how often the sign of each architecture difference (A0/A1r/A2 vs A1,
             only pairs with |delta| >= MDE on all folds) agrees with all 5 folds; picks the smallest m >= 90%
  seeds      seeds needed so that the SE of a candidate-minus-reference delta is <= MDE/2
  cost       median fit wall time -> GPU-hours and wall minutes per proxy; proxy time limit with margin
  harness    replay vs full max |MAE difference| per occurrence (deterministic CUDA: expect ~0)
Writes .rca/calibration.json (read by stage.py / compare.py / ledger render).

  python3 tools/rca/calibrate.py --full RUN [--seed-runs R1 R2] [--replay RUN] [--mde 25] [--write]
"""

import argparse
import itertools
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rca_common as C  # noqa: E402


def metrics(run):
    m = C.load_json(C.run_dir_meta(run) / "metrics.json")
    if not m:
        raise SystemExit(f"{run} not harvested")
    return m


def eq_tool(occ, arch, folds=None, seed=None):
    tools = {}
    for o in occ:
        if o["arch"] == arch and (folds is None or o["fold"] in folds) and (seed is None or o["seed"] == seed):
            tools.setdefault(o["tool"], []).append(o["mae_s"])
    return {u: sum(v) / len(v) for u, v in tools.items()}


def mean(d):
    return sum(d.values()) / len(d) if d else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", required=True)
    ap.add_argument("--seed-runs", nargs="*", default=[])
    ap.add_argument("--replay")
    ap.add_argument("--mde", type=float)
    ap.add_argument("--max-seeds", type=int, default=3)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    cfg = C.config()
    mde = a.mde or cfg["metrics"]["mde_s"]
    full = metrics(a.full)
    occ = full["occurrences"]
    archs = sorted({o["arch"] for o in occ})
    folds = sorted({o["fold"] for o in occ})
    notes = []

    # noise floor
    seed_occ = [o for o in occ if o["arch"] == "A1"]
    for r in a.seed_runs:
        seed_occ += [o for o in metrics(r)["occurrences"] if o["arch"] == "A1"]
    seeds = sorted({o["seed"] for o in seed_occ})
    per_seed = {s: mean(eq_tool(seed_occ, "A1", seed=s)) for s in seeds}
    sd = st.stdev(per_seed.values()) if len(per_seed) >= 2 else None
    if sd is None:
        notes.append("no seed runs: noise floor unknown, MDE kept at config value")

    # fold subset fidelity
    base = {a_: mean(eq_tool(occ, a_)) for a_ in archs}
    pairs = [(x, "A1") for x in archs if x != "A1" and "A1" in archs and abs(base[x] - base["A1"]) >= mde]
    fidelity = {}
    for m in range(1, len(folds) + 1):
        agree, total, dev = 0, 0, []
        for sub in itertools.combinations(folds, m):
            for x, y in pairs:
                dx = mean(eq_tool(occ, x, set(sub))) - mean(eq_tool(occ, y, set(sub)))
                df = base[x] - base[y]
                agree += (dx < 0) == (df < 0)
                total += 1
                dev.append(dx - df)
        fidelity[m] = dict(sign_agreement=agree / total if total else None, pairs=len(pairs),
                           sd_of_subset_delta_error=st.pstdev(dev) if len(dev) > 1 else 0.0)
    chosen_m = next((m for m in sorted(fidelity) if (fidelity[m]["sign_agreement"] or 0) >= 0.9), len(folds))
    if not pairs:
        notes.append(f"no architecture pair differs by >= MDE on all folds: fold fidelity untestable, keep all {len(folds)} folds")
        chosen_m = len(folds)
    best_sub = min(itertools.combinations(folds, chosen_m),
                   key=lambda sub: sum(abs((mean(eq_tool(occ, x, set(sub))) - mean(eq_tool(occ, y, set(sub))))
                                           - (base[x] - base[y])) for x, y in pairs) if pairs else 0)

    # seeds needed: SE(delta) ~ sd*sqrt(2/n) <= MDE/2
    n_seeds = 1
    eff_mde = mde
    if sd:
        n_seeds = max(1, math.ceil(8 * sd * sd / (mde * mde)))
        if n_seeds > a.max_seeds:
            eff_mde = round(2 * sd * math.sqrt(2 / a.max_seeds), 1)
            notes.append(f"noise needs {n_seeds} seeds for MDE {mde}; capped at {a.max_seeds}, MDE raised to {eff_mde} s")
            n_seeds = a.max_seeds
    seeds_used = list(range(n_seeds))

    # cost
    walls = [o for o in [full.get("wall", {}).get("median_s")] if o]
    fit_min = (walls[0] / 60) if walls else 4.0
    n_fits = len(["x" for _ in ["A1"] for _ in best_sub for _ in seeds_used for _ in range(4)])
    workers = cfg["ruche"]["workers_per_gpu"]
    elements = max(1, min(cfg["ruche"]["max_gpus_per_proxy"], math.ceil(n_fits / (2 * workers))))
    waves = math.ceil(n_fits / (elements * workers))
    wall_min = waves * fit_min * 1.3
    gpu_h = elements * wall_min / 60
    limit_min = max(30, int(math.ceil(wall_min * 2 / 15) * 15))

    harness = None
    if a.replay:
        rep = metrics(a.replay)["occurrences"]
        key = lambda o: (o["arch"], o["fold"], o["seed"], o["role"], o["tool"])  # noqa: E731
        fm = {key(o): o["mae_s"] for o in occ}
        diffs = [abs(o["mae_s"] - fm[key(o)]) for o in rep if key(o) in fm]
        harness = dict(compared=len(diffs), max_abs_diff_s=max(diffs) if diffs else None,
                       status="ok" if diffs and max(diffs) < 1e-6 else "DIFFERS")
        if harness["status"] != "ok":
            notes.append("replay does not reproduce the baseline exactly: check device/GPU model/determinism before "
                         "trusting small deltas")

    cal = dict(calibrated_at=C.now(), full_run=a.full, seed_runs=a.seed_runs, replay=a.replay, archs=["A1"],
               folds=list(best_sub), seeds=seeds_used, mde_s=eff_mde, config_mde_s=mde, seed_sd_s=sd,
               per_seed_equal_tool_mae_s=per_seed, fold_fidelity=fidelity, architecture_maes=base,
               fit_minutes=round(fit_min, 2), n_fits=n_fits, elements=elements, wall_minutes=round(wall_min, 1),
               gpu_hours_per_proxy=round(gpu_h, 2), proxy_time_limit=f"{limit_min // 60:02d}:{limit_min % 60:02d}:00",
               harness=harness, status="ok", notes="; ".join(notes))
    print(json.dumps(cal, indent=1))
    if a.write:
        C.save_json(C.rca_dir() / "calibration.json", cal)
        print("wrote .rca/calibration.json")


if __name__ == "__main__":
    main()
