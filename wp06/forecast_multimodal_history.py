"""Forecast one real pass using the multimodal checkpoint fitted without its tool."""

import argparse
import json

import torch
from wp01.acquire import sha
from wp02.data import CLOCK, load_series
from wp05.batch import pack
from wp05.fusion import Fusion
from wp05.replay import View, replay
from wp06.real_development import CACHE
from wp06.model import quantiles
from wp06.multimodal_features import OUT, CONFIG
from wp06.train_multimodal_history import ThreeWindowModel, multimodal_events


@torch.no_grad()
def forecast(ds, tool, passes, arm):
    folder = OUT / "multimodal"
    experiment = json.loads((folder / "result.json").read_bytes())
    manifest_path = OUT / "features/manifest.json"
    if experiment["protocol_sha256"] != sha(CONFIG) or experiment[
        "feature_manifest_sha256"
    ] != sha(manifest_path):
        raise ValueError("Incompatible experiment")
    (fold,) = [f for f in experiment["folds"][ds] if tool in f["query"]]
    a = fold["arms"][arm]
    path = folder / a["checkpoint"]
    if sha(path) != a["sha256"]:
        raise ValueError("Changed model artifact")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if (
        tool in ck["fit"]
        or tool not in ck["query"]
        or ck["dataset"] != ds
        or ck["arm"] != arm
    ):
        raise ValueError("Wrong checkpoint scope")
    cache = CACHE / ds
    if (
        sha(cache / (tool + ".npz"))
        != json.loads((cache / "manifest.json").read_bytes())["sha256"][tool]
    ):
        raise ValueError("Changed physical feature cache")
    series = load_series(cache, [tool])
    if not 1 <= passes <= len(series[tool].ids):
        raise ValueError("Pass outside recorded lifecycle")
    end = str(series[tool].ids[passes - 1])
    es = multimodal_events(
        ds, series, json.loads(manifest_path.read_bytes()), through_event=end
    )[tool]
    ps, _ = replay(es, View("physical"))
    m = ThreeWindowModel(
        Fusion("F0"), ck["basis"], ck["fb"].numpy(), ck["life"], ck["location"]
    )
    m.load_state_dict(ck["weights"])
    m.eval()
    out = m(m.prepare(pack([ps], ck["fb"].numpy())), arm == "lag")
    q = quantiles(out["filtered"].final[0], out["mu"][0, -1], out["sd"][0, -1])
    return dict(
        dataset=ds,
        tool=tool,
        event=end,
        elapsed_s=ps[-1].time,
        mean_s=float(out["mean"][0, -1]),
        raw90_s=[float(q[0]), float(q[-1])],
        passage_mean_s=float(out["passage_mean"][0, -1]),
        evidence_packets={k: sum(k in p.readings for p in ps) for k in "FIT"},
        fit_tools=ck["fit"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=list(CLOCK))
    parser.add_argument("tool")
    parser.add_argument("passes", type=int)
    parser.add_argument("--arm", choices=("no_lag", "lag"), default="lag")
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(
        json.dumps(forecast(args.dataset, args.tool, args.passes, args.arm), indent=2)
    )
