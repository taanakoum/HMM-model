#!/usr/bin/env python3
"""Dynamic leakage / causality probe over all three modalities (runs in the harvest job, CPU, p14 env).

For a sample of saved inner fits, rebuild the fit from its weights (wp09.reforecast.rebuild) and forecast each
inner-validation tool twice: on its full event list and on causal prefixes cut at 25/50/75% of its events.
Cutting the event list removes the future of force, photos and report text together. A causal model must give
IDENTICAL forecasts on every event the prefix still contains; any difference means information flows backwards
in time (a leak through replay, history, references, scaling, PCA or the HMM filter).

It also audits every normalisation module that records its fit scope (wp04.adapters.CoordinateScale, one per
modality/token kind): its statistics must come from the fit tools of that fit only.

Label isolation needs no probe here: rebuild() and forecast() receive inputs only (series/events, no targets),
and wp09.train's tests prove report labels cannot change forecasts. Static split checks live in metrics.py.

Output: rca_leakage.json  {status: ok|LEAK|skipped, max_abs_diff_s, checked, failures[]}

  python -B tools/rca/leakage_probe.py --run-dir . [--max-fits 4] [--tol 1e-6]
"""

import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=".")
    ap.add_argument("--max-fits", type=int, default=4)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--out", default="rca_leakage.json")
    a = ap.parse_args()
    rd = Path(a.run_dir).resolve()
    sys.path.insert(0, str(rd))
    out = dict(status="skipped", checked=0, failures=[], max_abs_diff_s=0.0)
    try:
        import numpy as np
        import torch
        from wp09 import paths
        from wp09.reforecast import forecast, rebuild
        from wp09.train import load_outer
        from wp05.replay import View
        paths.use_all_tool_caches()
        from wp07_repair.inputs import events_for
    except Exception as e:  # noqa: BLE001
        out["reason"] = f"{type(e).__name__}: {e}"
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(out)
        return
    fits = sorted(p for p in (rd / "artifacts/wp09/fits").rglob("inner*.json"))[: a.max_fits]
    worst = 0.0
    for f in fits:
        r = json.loads(f.read_bytes())
        saved = torch.load(f.with_suffix(".pt"), map_location="cpu", weights_only=False)
        _, series, _, _ = load_outer(r["dataset"], r["fold"])
        events = events_for(r["dataset"], series)
        core, cond = rebuild(r, saved, series)
        fit_tools = set(r.get("fit_scope", []))
        for name, mod in core.named_modules():  # per-modality scaling (wp04.adapters.CoordinateScale) audit
            fs = getattr(mod, "fit_scope", None)
            if fs:
                extra = set(fs) - fit_tools
                if extra:
                    out["failures"].append(f"{r['task']}: {name} normalisation fitted on non-fit tools {sorted(extra)}")
                out.setdefault("scales_checked", 0)
                out["scales_checked"] += 1
        nat = View("physical")
        for u in r["query_scope"]:
            full = forecast(core, cond, events, series, u, nat)
            idx = {e: i for i, e in enumerate(full["events"])}
            n = len(events[u])
            for frac in (0.25, 0.5, 0.75):
                cut = max(1, int(n * frac))
                ev = dict(events)
                ev[u] = events[u][:cut]
                try:
                    pre = forecast(core, cond, ev, series, u, nat)
                except Exception as e:  # noqa: BLE001
                    out["failures"].append(f"{r['task']} {u} prefix {frac}: forecast error {type(e).__name__}: {e}")
                    continue
                for key in ("mean", "passage", "lo", "hi"):
                    for e_, v in zip(pre["events"], pre[key]):
                        if e_ in idx:
                            d = abs(float(v) - float(full[key][idx[e_]]))
                            worst = max(worst, d)
                            if d > a.tol * max(1.0, abs(float(v))):
                                out["failures"].append(f"{r['task']} tool {u} prefix {frac}: {key} at {e_} differs by "
                                                       f"{d:.3g} s (future information reaches the past)")
                                break
            out["checked"] += 1
            if len(out["failures"]) > 20:
                break
    out.update(status="LEAK" if out["failures"] else "ok", max_abs_diff_s=worst, fits=[str(f.relative_to(rd)) for f in fits])
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("status", "checked", "max_abs_diff_s")}))
    if out["failures"]:
        print("\n".join(out["failures"][:10]))


if __name__ == "__main__":
    main()
