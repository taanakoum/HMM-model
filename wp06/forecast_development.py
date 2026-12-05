"""Replay a real development prefix using the fit that excluded its tool."""

import argparse
import json

import numpy as np
import torch

from wp01.acquire import sha
from wp02.data import CLOCK, Release, load_series
from wp05.pilot import cohort, source_reference
from wp05.replay import View, replay
from wp06.lifetime_readout import predict
from wp06.model import Integrated
from wp06.real_development import CACHE, force_events
from wp06.repair_development import DEST, PROTOCOL
from wp06.run import OUT


@torch.no_grad()
def forecast_prefix(dataset, tool, count):
    if count < 1:
        raise ValueError("A prefix requires at least one pass")
    result = json.loads((DEST / "result.json").read_bytes())
    release = Release()
    if (
        dataset not in CLOCK
        or tool not in release.read(dataset + "/folds.json")[0]["train"]
    ):
        raise ValueError("Expected an outer-fold-zero development tool")
    if (
        result["wp01_release"] != release.root.name
        or result["protocol_sha256"] != sha(PROTOCOL)
        or result["wp06_sha256"] != sha(OUT / "selected.pt")
    ):
        raise ValueError("Readout and feature or model identity disagree")
    (fold,) = [f for f in result["folds"][dataset] if tool in f["query"]]
    readout = fold["arms"]["force"]
    assert tool not in readout["fit"]
    path = CACHE / dataset
    if (
        sha(path / (tool + ".npz"))
        != json.loads((path / "manifest.json").read_bytes())["sha256"][tool]
    ):
        raise ValueError("Feature cache identity mismatch")
    torch.set_num_threads(2)
    train, ends = cohort(0, 32)
    model = Integrated(np.mean(list(ends.values())), source_reference(train)).eval()
    model.load_state_dict(torch.load(OUT / "selected.pt", weights_only=True))
    series = load_series(path, [tool])[tool]
    events = force_events(series)[:count]
    if len(events) != count:
        raise ValueError("Requested pass exceeds the recording")
    packets, _ = replay(events, View("physical", "permanent", "F"))
    state = model.start_tool(tool)
    for p in packets:
        state, out = model.step(state, tool, p)
    mean, lo, hi = predict(readout, p.time, float(out["mean"]))
    return dict(
        dataset=dataset,
        tool=tool,
        event=p.event,
        elapsed_s=p.time,
        frozen_mean_s=float(out["mean"]),
        corrected_mean_s=float(mean),
        empirical90_s=[float(lo), float(hi)],
        support=[],
        fit=readout["fit"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=list(CLOCK))
    parser.add_argument("tool")
    parser.add_argument("passes", type=int)
    a = parser.parse_args()
    print(json.dumps(forecast_prefix(a.dataset, a.tool, a.passes), indent=2))
