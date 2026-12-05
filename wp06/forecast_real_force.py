"""Evaluate a real-trained checkpoint on a chronological force prefix without loading targets."""

import argparse
import json

import torch

from wp01.acquire import sha
from wp02.data import CLOCK, Release, load_series
from wp05.batch import pack
from wp06.model import quantiles
from wp06.real_development import CACHE
from wp06.train_real_force import CFG, CONFIG, OUT, load_checkpoint, packets


@torch.no_grad()
def forecast(dataset, tool, passes, arm="no_lag"):
    if passes < 1 or arm not in ("no_lag", "lag"):
        raise ValueError("Invalid prefix or model arm")
    release = Release()
    dev = release.read(dataset + "/folds.json")[0]["train"]
    if tool not in dev:
        raise ValueError("Expected a development tool")
    run = json.loads((OUT / "result.json").read_bytes())
    if sha(CONFIG) != run["protocol_sha256"]:
        raise ValueError("Experiment identity mismatch")
    (fold,) = [f for f in run["folds"][dataset] if tool in f["query"]]
    arm_record = fold["arms"][arm]
    path = OUT / arm_record["checkpoint"]
    if sha(path) != arm_record["sha256"]:
        raise ValueError("Changed model checkpoint")
    torch.set_num_threads(CFG["threads"])
    model, ck = load_checkpoint(path)
    if (
        tool in ck["fit"]
        or tool not in ck["query"]
        or ck["dataset"] != dataset
        or ck["arm"] != arm
    ):
        raise ValueError("Incompatible tool or checkpoint")
    directory = CACHE / dataset
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if sha(directory / (tool + ".npz")) != manifest["sha256"][tool]:
        raise ValueError("Changed measured inputs")
    series = load_series(directory, [tool])[tool]
    if passes > len(series.ids):
        raise ValueError("Prefix exceeds recording")
    # Truncate even the raw replay inputs before any transformation.
    from dataclasses import replace, fields

    prefix = replace(
        series,
        **{
            f.name: getattr(series, f.name)[:passes]
            for f in fields(series)
            if f.name != "context"
        },
    )
    ps = packets(prefix)
    out = model(model.prepare(pack([ps], ck["fb"].numpy())), arm == "lag")
    lo, _, hi = quantiles(
        out["filtered"].log_gamma[0, -1], out["mu"][0, -1], out["sd"][0, -1]
    ).tolist()
    return dict(
        dataset=dataset,
        tool=tool,
        arm=arm,
        event=ps[-1].event,
        elapsed_s=ps[-1].time,
        mean_s=float(out["mean"][0, -1]),
        passage_s=float(out["passage_mean"][0, -1]),
        raw90_s=[lo, hi],
        fit_tools=ck["fit"],
        support=[],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=list(CLOCK))
    parser.add_argument("tool")
    parser.add_argument("passes", type=int)
    parser.add_argument("--arm", choices=("no_lag", "lag"), default="no_lag")
    a = parser.parse_args()
    print(json.dumps(forecast(a.dataset, a.tool, a.passes, a.arm), indent=2))
