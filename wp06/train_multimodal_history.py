"""Matched capped real-tool fits with trailing median force history and optional inspection/report tokens."""

from collections import deque
from dataclasses import replace
import json
import time

import numpy as np
import torch

from wp01.acquire import sha, write_json
from wp02.data import CLOCK
from wp05.pilot import payload
from wp05.replay import Event, Reading, Report, View, replay
from wp06.real_development import force_events
from wp06.train_real_force import RealForce, RMS, load_dataset, run_fold, summarize
from wp06.multimodal_features import OUT, CFG, CONFIG, canonical


def history3(b, scale):
    times = b["times"][0]
    x = b["physical"][0, :, RMS].double()
    known = x.isfinite() & scale.known[RMS]
    norm = torch.where(
        known, (x - scale.mean[RMS]) / scale.sd[RMS], float("nan")
    ).numpy()
    past = deque(maxlen=3)
    rows = np.zeros((len(times), 7))
    for i, t in enumerate(times.tolist()):
        if past:
            values = norm[list(past)]
            for axis in range(3):
                obs = values[:, axis]
                obs = obs[np.isfinite(obs)]
                if len(obs):
                    rows[i, axis] = np.median(obs)
                    rows[i, axis + 3] = len(obs) / 3
            rows[i, 6] = np.log1p((t - times[past[0]].item()) / 100)
        if known[i].any():
            past.append(i)
    return torch.from_numpy(rows)[None]


class ThreeWindowModel(RealForce):
    def prepare(self, b):
        return self.core.encode(b), history3(
            b, self.core.fusion.adapters.scales["physical"]
        )


def multimodal_events(ds, series, manifest, *, through_event=None):
    folder = OUT / "features"
    if manifest["protocol"] != sha(CONFIG) or manifest["text_sha256"] != sha(
        folder / "reports.npz"
    ):
        raise ValueError("Incompatible embedding manifest")
    with np.load(folder / "reports.npz") as f:
        text = dict(zip(f["text"], f["tokens"], strict=True))
    result = {}
    timelines = canonical(ds)
    for u in series:
        timeline = timelines[u]
        if through_event is not None:
            last = next(
                (i for i, e in enumerate(timeline) if e["event_id"] == through_event),
                None,
            )
            if last is None:
                raise ValueError("Unknown prefix endpoint")
            timeline = timeline[: last + 1]
        rec = manifest["tools"][ds][u]
        path = folder / rec["file"]
        if sha(path) != rec["sha256"]:
            raise ValueError("Image cache changed")
        with np.load(path) as f:
            images = {
                k: (h, v)
                for k, h, v in zip(f["events"], f["hashes"], f["tokens"], strict=True)
            }
        forces = {e.key: e for e in force_events(series[u])}
        events = []
        for e in timeline:
            key = e["event_id"]
            t = e["tau_s"]
            if e["kind"] == "pass_end":
                event = forces[key]
                phrase = rec["reports"].get(key)
                if phrase and event.raw:
                    parent = event.raw[0].key
                    r = Reading(
                        "T",
                        key + "/report",
                        t,
                        payload("T", text[phrase], np.ones(1, bool)),
                    )
                    event = replace(
                        event, report=Report(r.key, (parent,), {(parent,): r})
                    )
            else:
                raw = ()
                if e["source_id"]:
                    h, v = images[key]
                    if h != e["source_hash"]:
                        raise ValueError("Inspection identity differs from release")
                    raw = (Reading("I", str(h), t, payload("I", v, np.ones(9, bool))),)
                event = Event(key, e["operation"], t, raw, query=False)
            events.append(event)
        result[u] = events
    return result


def views(events, v):
    return {u: replay(es, v)[0] for u, es in events.items()}


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=("force", "multimodal"))
    parser.add_argument("--seed", type=int, choices=(607, 608), default=607)
    args = parser.parse_args()
    family = args.family
    seed = args.seed
    protocol = (
        CONFIG
        if seed == 607
        else CONFIG.with_name("real-multimodal-history-seed608.json")
    )
    start = time.monotonic()
    deadline = start + CFG["train_cap_s"]
    torch.set_num_threads(CFG["threads"])
    folder = (OUT if seed == 607 else OUT / "seed608") / family
    folder.mkdir(exist_ok=True, parents=True)
    manifest_path = OUT / "features/manifest.json"
    result = {}
    for ds in CLOCK:
        fold, series, tails, labels = load_dataset(ds)
        sequences = None
        scenarios = None
        if family == "multimodal":
            events = multimodal_events(
                ds, series, json.loads(manifest_path.read_bytes())
            )
            sequences = views(events, View("physical"))
            scenarios = {
                "no_image": views(events, View("physical", "permanent", "FT")),
                "no_report": views(events, View("physical", "permanent", "FI")),
                "block_11_15": views(
                    events,
                    View("physical", "fixed_block", onset=11, length=5, hidden="FIT"),
                ),
            }
        result[ds] = []
        for i, rot in enumerate(fold["inner"]):
            f = run_fold(
                ds,
                i,
                rot,
                series,
                tails,
                labels,
                deadline,
                sequences=sequences,
                model_class=ThreeWindowModel,
                destination=folder,
                protocol=protocol,
                seed=seed,
                scenarios=scenarios,
            )
            if family == "multimodal":
                assert all(v > 0 for v in f["arms"]["lag"]["pooling_weight_changes"])
            result[ds].append(f)
            print(ds, family, i, flush=True)
    if time.monotonic() > deadline:
        raise TimeoutError("Training cap exceeded")
    write_json(
        folder / "result.json",
        dict(
            protocol_sha256=sha(protocol),
            seed=seed,
            feature_manifest_sha256=sha(manifest_path)
            if family == "multimodal"
            else None,
            folds=result,
            wall_s=time.monotonic() - start,
            device="cpu",
            support=[],
            outer_unlock=False,
        ),
    )
    summarize(result, folder)


if __name__ == "__main__":
    main()
