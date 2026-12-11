"""Rebuild a finished WP09 fit from its saved weights and forecast again, on CPU, without re-fitting.

Use it for any evaluation that does not change training: new outage views, more quantiles, another
adaptation variant, or a check of stored forecasts. Needs the results archive (fits + feature caches).

  python -B -m wp09.reforecast nonastreda 0 A1 0 refit --check      # recompute stored natural forecasts
  python -B -m wp09.reforecast nonastreda 0 A1 0 inner2 --view physical/subset/FI

Same weights give the same forecasts on CPU and GPU to float tolerance (tests/unit/test_wp09_e2e.py),
so a GPU-trained fit can be re-evaluated on a laptop.
"""

import argparse
import json

import numpy as np
import torch

from wp02.features import fallback_reference
from wp05.pilot import suites
from wp05.replay import View, replay
from wp06.model import Integrated, quantiles
from . import paths
from .reference import make_fusion, pack_for
from .train import arch_spec, device_conditions, load_outer, result_path


def rebuild(result, saved, series):
    """(core, conditions) of a saved fit; `series` must hold its fit tools."""
    arm, regimes, options = arch_spec(result["architecture"])
    fb = fallback_reference([series[u] for u in result["fit_scope"]])
    obs = saved["observation_map"]
    extra = 0
    if options.get("wear_state"):  # IT-004: the causal wear-state module (its buffers and weights are in the save)
        from .wear_state import DESCRIPTORS, WearState

        extra = DESCRIPTORS
    core = Integrated(result["life_s"], fb, arm=arm, regimes=regimes, extra=extra, source_components=(make_fusion(arm, options, result.get("fusion_carry_forward", False)), obs))
    if extra:
        d_h = saved["weights"]["wear_state.wear_head.weight"].shape[1]
        core.wear_state = WearState(torch.nn.Linear(d_h, 1), d_h, 1.0)
    if options.get("life_filter"):  # IT-005: prior life is a saved buffer
        from .life_filter import LifeFilter

        core.life_filter = LifeFilter(core.hmm.config.states, extra, 1.0)
    core.load_state_dict(saved["weights"])
    cond = device_conditions([series[u].context for u in result["fit_scope"]])
    cond.load_state_dict(saved["conditions"])
    return core.eval(), cond.eval()


@torch.no_grad()
def forecast(core, cond, events, series, u, view):
    tr = replay(events[u], view)[0]
    b = pack_for(core.fusion)([tr], core.fallback)
    c = cond([series[u].context])
    b["c_event"] = c[:, None].expand(-1, b["times"].shape[1], -1)
    b["c_interval"] = b["c_event"]
    o = core.forward_sequence(b)
    i = [j for j, p in enumerate(tr) if p.query]
    q = quantiles(o["filtered"].log_gamma[0, i], o["mu"][0, i], o["sd"][0, i])
    return dict(events=[tr[j].event for j in i], mean=o["mean"][0, i].tolist(),
                passage=o["passage_mean"][0, i].tolist(), lo=q[:, 0].tolist(), median=q[:, 1].tolist(),
                hi=q[:, 2].tolist())


def views():
    return {"physical/natural": View("physical"), **dict(suites(large=True))}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("dataset")
    a.add_argument("fold", type=int)
    a.add_argument("arch")
    a.add_argument("seed", type=int)
    a.add_argument("role")
    a.add_argument("--view", default="physical/natural")
    a.add_argument("--check", action="store_true", help="compare with the stored natural-view forecasts")
    x = a.parse_args()
    paths.use_all_tool_caches()
    from wp07_repair.inputs import events_for

    path = result_path(x.dataset, x.fold, x.arch, x.seed, x.role)
    result = json.loads(path.read_bytes())
    saved = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=False)
    _, series, _, _ = load_outer(x.dataset, x.fold)
    events = events_for(x.dataset, series)
    core, cond = rebuild(result, saved, series)
    view = "physical/natural" if x.check else x.view
    out = {u: forecast(core, cond, events, series, u, views()[view]) for u in result["query_scope"]}
    if x.check:
        worst = max(float(np.max(np.abs(np.array(out[u]["mean"]) - np.array(result["predictions"][u][view]["mean"]))))
                    for u in out)
        print(f"max |reforecast - stored| = {worst:.3g} s (device of the fit: {result.get('device', 'cpu')})")
    else:
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
