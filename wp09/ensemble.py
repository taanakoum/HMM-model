"""Idea 1 (registered 2026-11-28, before any WP09 result): equal-weight average of the 5 fits of a fold.

For each (dataset, fold, architecture, seed), the 4 inner fits (each trained on a different subset
of the outer-training tools, with its own monitor tool) and the refit are already trained. Their
test-tool forecasts are combined as an EQUAL-WEIGHT MIXTURE of the 5 predictive distributions:

  p_bag(y) = (1/5) sum_m p_m(y)      (each p_m a lognormal mixture over HMM states)

  mean, first-passage mean, P(RUL <= 300 s): the average of the members' values (exact for a mixture)
  quantiles: of the pooled mixture (all members' components with weights gamma_m / 5)

Registered rules (no tuning after results): equal weights, all 5 fits, no recalibration
(the refit's interval calibration does not transfer; intervals are reported uncalibrated), no
warning thresholds. The refit alone stays the primary contract result; '<arch>+bag' is secondary and
always reported. Guarantees: the bag's NLL is never worse than its members' average NLL (Jensen),
and its mean-forecast absolute error never exceeds the members' average error, per query.
"""

import argparse
import json
import math

import numpy as np
import torch

from wp05.batch import pack
from wp06.model import quantiles
from wp05.replay import replay
from .reference import pack_for, RefFusion, pack_ref, prefix_reference
from .stack import apply as stack_apply, force_visible


def place(core, cond, dev):
    """Move a rebuilt fit (weights, PCA observation map, condition module) to `dev`."""
    core.to(dev)
    core.map = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in core.map.items()}
    cond.to(dev)
    return core.eval(), cond.eval()


@torch.no_grad()
def member_outputs(core, cond, traces, context, dev, refs=None):
    """Raw predictive distributions of one fit at every query event of each trace (one tool, several views),
    in ONE padded forward pass (padding is masked, as in training batches of several tools)."""
    from wp07_repair.warning import neural_risk300, risk300
    from .train import to_device

    packed = (pack_ref(traces, core.fallback, refs) if isinstance(core.fusion, RefFusion)
              else pack_for(core.fusion)(traces, core.fallback))  # raw force windows for trained encoders
    b = to_device(packed, dev)
    c = cond([context] * len(traces))
    b["c_event"] = c[:, None].expand(-1, b["times"].shape[1], -1)
    b["c_interval"] = b["c_event"]
    o = core.forward_sequence(b)
    lg, ctmc, neural = o["filtered"].log_gamma, risk300(o), neural_risk300(o)
    out = []
    for n, tr in enumerate(traces):
        i = [j for j, p in enumerate(tr) if p.query]
        out.append(dict(events=[tr[j].event for j in i], tau_s=[float(tr[j].time) for j in i],
                        realized=["".join(tr[j].readings) for j in i],
                        log_gamma=lg[n, i].double().cpu(),
                        **{key: o[key][n, i].double().cpu() for key in ("mu", "sd", "mean", "passage_mean")},
                        ctmc=ctmc[n, i].double().cpu(), neural=neural[n, i].double().cpu()))
    return out


def mixture(outs, full, labels=None):
    """Equal-weight mixture of member outputs (same tool, same view); same keys as the fit forecasts."""
    if any(o["events"] != outs[0]["events"] for o in outs):
        raise ValueError("Ensemble members disagree on the query events")
    m = len(outs)
    lg = torch.cat([o["log_gamma"] - math.log(m) for o in outs], -1)
    mu = torch.cat([o["mu"] for o in outs], -1)
    sd = torch.cat([o["sd"] for o in outs], -1)
    q = quantiles(lg, mu, sd)

    def avg(key):
        return torch.stack([o[key] for o in outs]).mean(0).tolist()

    rec = dict(events=outs[0]["events"], tau_s=outs[0]["tau_s"], mean=avg("mean"), passage=avg("passage_mean"),
               lo=q[:, 0].tolist(), median=q[:, 1].tolist(), hi=q[:, 2].tolist(), realized=outs[0]["realized"])
    if full:
        rec.update(ctmc=avg("ctmc"), neural=avg("neural"), gamma=lg.exp().tolist(), mu=mu.tolist(), sd=sd.tolist())
    if labels is not None:
        rec["y"] = [labels.get(e, None) for e in rec["events"]]
    return rec


def ensemble(members, events, series, units, views, dev, labels=None, chunk=24):
    """{tool: {view: mixture forecast}}; members = [(core, cond)], views = [(name, View)].

    Each tool's view traces are replayed once and forecast by every member in padded batches of `chunk`
    views; the embedding references (A1r) depend on the traces only and are computed once per batch."""
    out = {}
    for u in units:
        traces = [(name, replay(events[u], v)[0]) for name, v in views]
        outs = {name: [] for name, _ in views}
        for i in range(0, len(traces), chunk):
            part = traces[i: i + chunk]
            trs = [tr for _, tr in part]
            refs = prefix_reference(trs) if any(isinstance(c.fusion, RefFusion) for c, _ in members) else None
            for core, cond in members:
                for (name, _), tr, o in zip(part, trs, member_outputs(core, cond, trs, series[u].context, dev, refs)):
                    st = core.__dict__.get("stack")  # RCA IT-026: stacked member point forecast
                    if st is not None:
                        qi = [j for j, p in enumerate(tr) if p.query]
                        # RCA IT-029: stack_apply returns (point, ridge); the whole pair used to become "mean"
                        point, _ = stack_apply(st, series[u], o["events"], force_visible(tr, qi), o["mean"].numpy())
                        o["mean"] = torch.as_tensor(point, dtype=o["mean"].dtype)
                    outs[name].append(o)
        out[u] = {name: mixture(outs[name], name == "physical/natural", labels) for name, _ in views}
    return out


def inner_members(ds, k, arch, seed, series, dev):
    """The 4 saved inner fits of (ds, k, arch, seed), rebuilt on `dev` (same device as the refit)."""
    from .reforecast import rebuild
    from .train import result_path

    out, tasks = [], []
    for r in range(4):
        path = result_path(ds, k, arch, seed, f"inner{r}")
        res = json.loads(path.read_bytes())
        saved = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=False)
        out.append(place(*rebuild(res, saved, series), dev))
        tasks.append(res["task"])
    return out, tasks


def main():
    """Check (default) or rebuild (--write) the bag of a finished refit from the 5 saved fits; never re-fits.

      python -B -m wp09.ensemble nonastreda 0 A1 0           # compare the stored natural-view bag
      python -B -m wp09.ensemble nonastreda 0 A1 0 --write   # (re)compute all 88 views into the refit JSON
    --write is the recovery path when a refit's bag failed or was interrupted (collect names the command). It runs
    on this machine's CPU: the same weights forecast the same on CPU and GPU to about 1e-4 relative."""
    import time

    a = argparse.ArgumentParser()
    for name, kind in (("dataset", str), ("fold", int), ("arch", str), ("seed", int)):
        a.add_argument(name, type=kind)
    a.add_argument("--write", action="store_true", help="recompute every view and store it in the refit JSON")
    x = a.parse_args()
    from wp01.acquire import write_json
    from wp05.pilot import suites
    from . import paths
    from .reforecast import rebuild, views
    from .train import P, check_forecast, load_outer, report_labels_for, result_path, task_id

    paths.use_all_tool_caches()
    from wp07_repair.inputs import events_for

    path = result_path(x.dataset, x.fold, x.arch, x.seed, "refit")
    res = json.loads(path.read_bytes())
    fold, series, _, _ = load_outer(x.dataset, x.fold)
    events = events_for(x.dataset, series)
    dev = torch.device("cpu")
    start = time.monotonic()
    members, tasks = inner_members(x.dataset, x.fold, x.arch, x.seed, series, dev)
    saved = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=False)
    members.append(place(*rebuild(res, saved, series), dev))
    if not x.write:
        stored = (res.get("ensemble") or {}).get("predictions")
        if not stored:
            raise SystemExit(f"{path} holds no bag ({res.get('ensemble')}); use --write to compute it")
        got = ensemble(members, events, series, res["query_scope"], [("physical/natural", views()["physical/natural"])], dev)
        worst = max(float(np.max(np.abs(np.array(got[u]["physical/natural"]["mean"])
                                        - np.array(stored[u]["physical/natural"]["mean"])))) for u in got)
        print(f"max |recomputed - stored| bag mean = {worst:.3g} s (fits trained on {res.get('device', 'cpu')})")
        return
    vs = [("physical/natural", views()["physical/natural"])] + [(n, v) for n, v in suites(large=True)
                                                                 if n != "physical/natural"]
    labels = report_labels_for(x.dataset, fold["test"], series) if not P.get("seal_test", True) else None
    pred = ensemble(members, events, series, res["query_scope"], vs, dev, labels)
    for u, by in pred.items():
        for name, rec in by.items():
            check_forecast(rec, f"bag {path} tool {u} view {name}")
    res["ensemble"] = dict(members=tasks + [task_id(x.dataset, x.fold, x.arch, x.seed, "refit")], weights="equal",
                           calibrated=False, predictions=pred, wall_s=time.monotonic() - start,
                           computed_on="cpu (wp09.ensemble --write recovery)")
    res["warnings"] = [w for w in res.get("warnings", []) if not w.startswith("bag: failed")]
    tmp = path.with_suffix(".bag.tmp")
    write_json(tmp, res)
    tmp.replace(path)
    print(f"wrote the bag of {len(members)} fits x {len(vs)} views into {path}")


if __name__ == "__main__":
    main()
