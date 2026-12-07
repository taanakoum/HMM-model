"""Post-run health report of a WP09 run: faults, convergence, overfitting and generalization.

Reads every fit result of the current freeze (inner fits, refits and study fits; nothing is re-fitted) and
writes artifacts/wp09/score/diagnostics.json and diagnostics.md. It never changes a result and always exits 0:
it is for debugging the run, not a gate (the gates are wp09.train's assertions and slurm/collect_wp09.sh).

  python -B -m wp09.diagnose            # on Ruche (collect job) or on the laptop after downloading results

Sections
  1. inventory      fits found per role and architecture, devices, wall times, the slowest fits
  2. warnings       every runtime warning (wp09.train.WARN thresholds), counted by kind and listed per fit
  3. convergence    per architecture and phase: share of inner fits stopped by the ceiling, best-epoch median
                    and spread across the 4 inner fits of a configuration (an unstable refit epoch count)
  4. gradients      per architecture and phase: median / max pre-clip norm, share of clipped steps
  5. overfitting    training-tool vs prediction-tool MAE (generalization ratio), inner and refit; monitor rise
                    after the best epoch
  6. forecasts      neural vs first-passage vs elapsed-life MAE per architecture; flat forecasts; HMM stage
                    progression and collapse
  7. fusion         modality presence, F1 interaction rate, gate weights; A1r reference coverage
  8. bag            '<arch>+bag' vs refit MAE per test tool (labels attached in unsealed runs)
  9. tools          the test tools with the largest error relative to elapsed life
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from wp01.acquire import sha, write_json
from . import paths
from .train import OUT, P, ROLES

REPORT = Path(OUT).parents[0] / "score"


def kind_of(w):
    """Warning text without its numbers and tool names, to count warnings of the same kind."""
    w = re.sub(r"tool \S+", "tool *", w.split(" (")[0])
    return re.sub(r"-?\d+(\.\d+)?(e-?\d+)?%?", "#", w)


def _med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _mae(p, key="mean"):
    keep = [i for i, y in enumerate(p.get("y") or []) if y is not None and y > 0]
    if not keep:
        return None
    return float(np.mean([abs(p[key][i] - p["y"][i]) for i in keep]))


def _elapsed_mae(p, life):
    keep = [i for i, y in enumerate(p.get("y") or []) if y is not None and y > 0]
    if not keep:
        return None
    return float(np.mean([abs(max(0.0, life - p["tau_s"][i]) - p["y"][i]) for i in keep]))


def load(freeze):
    fits, studies, other = [], [], 0
    for f in sorted(Path(OUT).rglob("*.json")):
        r = json.loads(f.read_bytes())
        if r.get("freeze_sha256") != freeze:
            other += 1
            continue
        (studies if r.get("role") == "study" else fits).append(r)
    return fits, studies, other


def report(fits, studies, other):
    out = {}
    by_arch_role = Counter((r["architecture"], r["role"]) for r in fits)
    walls = sorted(((r.get("wall_s", 0.0), r["task"]) for r in fits + studies), reverse=True)
    out["inventory"] = dict(
        fits=len(fits), study_fits=len(studies), other_freeze=other,
        per_architecture={a: {ro: by_arch_role.get((a, ro), 0) for ro in ROLES} for a in sorted({a for a, _ in by_arch_role})},
        devices=sorted({r.get("device", "cpu") for r in fits + studies}),
        wall_s=dict(median=_med([w for w, _ in walls]), max=walls[0][0] if walls else None),
        slowest=[dict(task=t, wall_s=round(w)) for w, t in walls[:5]],
        bag_wall_s=_med([r["ensemble"].get("wall_s") for r in fits if "predictions" in r.get("ensemble", {})]),
        bag_errors={r["task"]: r["ensemble"]["error"] for r in fits if "error" in r.get("ensemble", {})})

    kinds, listed = Counter(), {}
    for r in fits + studies:
        ws = r.get("warnings") or []
        if ws:
            listed[r["task"]] = ws
        for w in ws:
            kinds[kind_of(w)] += 1
    out["warnings"] = dict(total=sum(len(v) for v in listed.values()), fits_with_warnings=len(listed),
                           by_kind=dict(kinds.most_common()), per_fit=listed)

    conv = defaultdict(lambda: defaultdict(list))
    spread = defaultdict(list)
    grads = defaultdict(lambda: defaultdict(list))
    for r in fits:
        for phase, h in r["history"].items():
            g = grads[r["architecture"]][phase]
            g.append((h["grad_norm"]["total"], h["clipped_fraction"]))
            if r["role"].startswith("inner"):
                limit = (r.get("ceilings") or P["phase_ceilings"])[phase]
                conv[r["architecture"]][phase].append((h["best_epoch"], h["epochs_run"], h["best_epoch"] == limit))
    for c in {(r["dataset"], r["fold"], r["architecture"], r["seed"]) for r in fits}:
        inner = [r for r in fits if (r["dataset"], r["fold"], r["architecture"], r["seed"]) == c and r["role"] != "refit"]
        for phase in P["phase_ceilings"]:
            bests = [r["history"][phase]["best_epoch"] for r in inner if phase in r["history"]]
            if len(bests) >= 2:
                spread[(c[2], phase)].append(max(bests) - min(bests))
    out["convergence"] = {a: {ph: dict(inner_fits=len(v), hit_ceiling=float(np.mean([x[2] for x in v])),
                                       best_epoch_median=_med([x[0] for x in v]),
                                       epochs_run_median=_med([x[1] for x in v]),
                                       inner_best_epoch_spread_median=_med(spread.get((a, ph), [])))
                              for ph, v in phases.items()} for a, phases in conv.items()}
    out["gradients"] = {a: {ph: dict(median_norm=_med([x for n, _ in v for x in n]),
                                     max_norm=float(max(x for n, _ in v for x in n)) if v else None,
                                     clipped_share=_mean([x for _, c in v for x in c]))
                            for ph, v in phases.items()} for a, phases in grads.items()}

    gen = defaultdict(lambda: defaultdict(list))
    rise = defaultdict(list)
    for r in fits:
        d = (r.get("diagnostics") or {}).get("generalization", {})
        side = "inner" if r["role"].startswith("inner") else "refit"
        if d.get("generalization_ratio") is not None:
            gen[r["architecture"]][side].append((d["train_tools"]["mae_s"], d["predict_tools"]["mae_s"],
                                                 d["generalization_ratio"]))
        for phase, h in r["history"].items():
            if h.get("monitor"):
                b = min(h["monitor"])
                if b > 0:
                    rise[r["architecture"]].append(h["monitor"][-1] / b - 1)
    out["overfitting"] = {a: dict(**{side: dict(fits=len(v), train_tool_mae_s=_med([x[0] for x in v]),
                                                predict_tool_mae_s=_med([x[1] for x in v]),
                                                generalization_ratio_median=_med([x[2] for x in v]),
                                                generalization_ratio_max=max(x[2] for x in v))
                                     for side, v in sides.items()},
                                  monitor_rise_after_best_median=_med(rise.get(a, [])))
                          for a, sides in gen.items()}

    fc = defaultdict(lambda: defaultdict(list))
    hm = defaultdict(lambda: defaultdict(list))
    tools = defaultdict(dict)
    for r in fits:
        if r["role"] != "refit":
            continue
        for u, vs in r["predictions"].items():
            p = vs["physical/natural"]
            m, fp, el = _mae(p), _mae(p, "passage"), _elapsed_mae(p, r["life_s"])
            if m is not None:
                fc[r["architecture"]]["neural"].append(m)
                fc[r["architecture"]]["first_passage"].append(fp)
                fc[r["architecture"]]["elapsed_life"].append(el)
                tools[u][r["architecture"]] = dict(mae_s=m, elapsed_mae_s=el)
        for u, h in ((r.get("diagnostics") or {}).get("hmm") or {}).items():
            hm[r["architecture"]]["corr"].append(h["stage_time_corr"])
            hm[r["architecture"]]["top"].append(h["mean_top_state_prob"])
            hm[r["architecture"]]["advance"].append(h["stage_last"] - h["stage_first"])
    out["forecasts"] = {a: dict(**{k: dict(equal_tool_mae_s=_mean(v), tools=len([x for x in v if x is not None]))
                                   for k, v in d.items()},
                                hmm=dict(stage_time_corr_median=_med(hm[a]["corr"]),
                                         stage_advance_median=_med(hm[a]["advance"]),
                                         mean_top_state_prob_median=_med(hm[a]["top"])))
                        for a, d in fc.items()}

    fu = defaultdict(lambda: defaultdict(list))
    for r in fits:
        d = (r.get("diagnostics") or {}).get("fusion")
        if not d:
            continue
        a = r["architecture"]
        fu[a]["interaction"].append(d["f1_interaction_events"] / max(d["active_events"], 1))
        fu[a]["multi"].append(d["multi_fresh_events"] / max(d["active_events"], 1))
        for n, v in d["fresh_share"].items():
            fu[a]["fresh_" + n].append(v)
        for n, v in d["gate_weight_when_competing"].items():
            fu[a]["gate_" + n].append(v)
        for n, v in ((r.get("diagnostics") or {}).get("reference") or {}).items():
            for st, x in v.items():
                fu[a][f"reference_{n}_{st}"].append(x)
    out["fusion"] = {a: {k: _mean(v) for k, v in d.items()} for a, d in fu.items()}

    bag = defaultdict(list)
    for r in fits:
        if r["role"] == "refit" and "predictions" in r.get("ensemble", {}):
            for u, vs in r["ensemble"]["predictions"].items():
                b, s = _mae(vs["physical/natural"]), _mae(r["predictions"][u]["physical/natural"])
                if b is not None and s is not None:
                    bag[r["architecture"]].append(dict(tool=u, fold=r["fold"], bag_mae_s=b, refit_mae_s=s))
    out["bag"] = {a: dict(tools=len(v), bag_mae_s=_mean([x["bag_mae_s"] for x in v]),
                          refit_mae_s=_mean([x["refit_mae_s"] for x in v]),
                          bag_better=sum(x["bag_mae_s"] < x["refit_mae_s"] for x in v), per_tool=v)
                  for a, v in bag.items()}

    rel = sorted(((d["mae_s"] / d["elapsed_mae_s"], u, a) for u, ds in tools.items() for a, d in ds.items()
                  if d["elapsed_mae_s"]), reverse=True)
    out["tools"] = dict(worst_relative_to_elapsed=[dict(tool=u, architecture=a, mae_over_elapsed=round(x, 3))
                                                   for x, u, a in rel[:10]],
                        per_tool=tools)
    return out


def markdown(d):
    lines = ["# WP09 run diagnostics", ""]
    inv = d["inventory"]
    lines += [f"Fits {inv['fits']} (+{inv['study_fits']} study), other freeze {inv['other_freeze']}, devices "
              f"{inv['devices']}, median wall {inv['wall_s']['median']:.0f} s, max {inv['wall_s']['max']:.0f} s"
              if inv["fits"] else "No fits of the current freeze.", ""]
    w = d["warnings"]
    lines += [f"## Warnings: {w['total']} in {w['fits_with_warnings']} fits", ""]
    lines += [f"- {k}: {v}" for k, v in w["by_kind"].items()] + [""]

    def table(title, rows, cols):
        if not rows:
            return []
        out = [f"## {title}", "", "| " + " | ".join(["", *cols]) + " |", "|" + "---|" * (len(cols) + 1)]
        for name, r in rows.items():
            out.append("| " + " | ".join([name, *[("–" if r.get(c) is None else
                                                   (f"{r[c]:.3g}" if isinstance(r[c], float) else str(r[c])))
                                                  for c in cols]]) + " |")
        return out + [""]

    conv = {f"{a} {ph}": v for a, phs in d["convergence"].items() for ph, v in phs.items()}
    lines += table("Convergence (inner fits)", conv, ["hit_ceiling", "best_epoch_median", "epochs_run_median",
                                                      "inner_best_epoch_spread_median"])
    grads = {f"{a} {ph}": v for a, phs in d["gradients"].items() for ph, v in phs.items()}
    lines += table("Gradients", grads, ["median_norm", "max_norm", "clipped_share"])
    ov = {f"{a} {side}": v for a, x in d["overfitting"].items() for side, v in x.items() if isinstance(v, dict)}
    lines += table("Overfitting / generalization", ov, ["fits", "train_tool_mae_s", "predict_tool_mae_s",
                                                        "generalization_ratio_median", "generalization_ratio_max"])
    fc = {a: dict(neural=v["neural"]["equal_tool_mae_s"], first_passage=v["first_passage"]["equal_tool_mae_s"],
                  elapsed=v["elapsed_life"]["equal_tool_mae_s"], **v["hmm"]) for a, v in d["forecasts"].items()}
    lines += table("Refit forecasts (natural view)", fc, ["neural", "first_passage", "elapsed", "stage_time_corr_median",
                                                          "stage_advance_median", "mean_top_state_prob_median"])
    lines += table("Fusion", d["fusion"], sorted({k for v in d["fusion"].values() for k in v}))
    lines += table("Bag vs refit", {a: {k: v[k] for k in ("tools", "bag_mae_s", "refit_mae_s", "bag_better")}
                                    for a, v in d["bag"].items()}, ["tools", "bag_mae_s", "refit_mae_s", "bag_better"])
    worst = d["tools"]["worst_relative_to_elapsed"]
    if worst:
        lines += ["## Hardest test tools (refit MAE / elapsed-life MAE)", ""]
        lines += [f"- {x['tool']} {x['architecture']}: {x['mae_over_elapsed']}" for x in worst] + [""]
    return "\n".join(lines)


def main():
    freeze = sha(paths.FREEZE) if paths.FREEZE.exists() else None
    fits, studies, other = load(freeze)
    d = report(fits, studies, other)
    d["freeze_sha256"] = freeze
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(REPORT / "diagnostics.json", d)
    (REPORT / "diagnostics.md").write_text(markdown(d), encoding="utf8")
    w = d["warnings"]
    print(f"diagnostics: {len(fits)} fits, {w['total']} warnings in {w['fits_with_warnings']} fits -> "
          f"{REPORT / 'diagnostics.md'}")
    for k, v in list(w["by_kind"].items())[:8]:
        print(f"  {v:4d} x {k}")
    # RCA IT-005 discriminator (trend features vs the model's inner residuals); diagnostic only, never fails the run
    try:
        from . import trend_probe
        if trend_probe.REFERENCE.exists():
            trend_probe.main_from_diagnose()
    except Exception as e:  # noqa: BLE001
        print(f"trend_probe failed: {type(e).__name__}: {e}")
    # RCA IT-008 encoder probe (frozen Mantis embeddings vs descriptors); diagnostic only, never fails the run
    try:
        from . import encoder_probe, trend_probe
        if trend_probe.REFERENCE.exists():
            encoder_probe.main_from_diagnose()
    except Exception as e:  # noqa: BLE001
        print(f"encoder_probe failed: {type(e).__name__}: {e}")
    # RCA IT-025 stacking probe (neural forecast blended with the ridge control); diagnostic only, never fails the run
    try:
        from . import stack_probe
        if stack_probe.REFERENCES:
            stack_probe.main_from_diagnose()
    except Exception as e:  # noqa: BLE001
        print(f"stack_probe failed: {type(e).__name__}: {e}")
    # VLT-HMM M1 (RCA IT-010): read-only dataset audit; diagnostic only, never fails the run
    try:
        from wp10 import audit
        audit.main()
    except Exception as e:  # noqa: BLE001
        print(f"wp10 audit failed: {type(e).__name__}: {e}")
    # VLT-HMM M1b (RCA IT-011): synthetic maintenance logs from label-free inputs; never fails the run
    try:
        from wp10.text import build as logs_build
        logs_build.main()
        from wp10.text import diagnostics as logs_diag
        from wp10.text import embed as logs_embed
        logs_embed.main()
        logs_diag.main()
    except Exception as e:  # noqa: BLE001
        print(f"wp10 logs failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
