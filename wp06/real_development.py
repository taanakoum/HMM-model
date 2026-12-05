"""Frozen WP06 diagnostic on real outer-fold-zero development tools only."""

import json
from pathlib import Path

import numpy as np
import torch

from wp01.acquire import sha, write_json
from wp02.data import CLOCK, Release, load_series
from wp05.batch import SHAPES, pack
from wp05.pilot import cohort, payload, real_replay, source_reference
from wp05.replay import Event, Reading, View, replay
from wp06.model import Integrated, quantiles
from wp06.run import OUT, ROOT

CACHE = (
    ROOT
    / "artifacts/wp02/cache/bc2f960c95b2bf595953aa11d63ef8f67cbe4d0b2f959270cd6350b7a6600d8c"
)


def force_events(series):
    events = []
    for event, op, t, absolute, joint, key in zip(
        series.ids,
        series.operation,
        series.tau,
        series.absolute,
        series.joint,
        series.force_hash,
        strict=True,
    ):
        raw = ()
        if key and np.isfinite(absolute).any():
            shape = SHAPES["F"]
            data = payload(
                "F",
                np.zeros(shape, np.float32),
                np.zeros(shape[:-1], bool),
                absolute=absolute,
                joint=joint,
                axes=np.isfinite(absolute).any(1),
            )
            raw = (Reading("F", str(key), float(t), data),)
        events.append(Event(str(event), int(op), float(t), raw))
    return events


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    train, ends = cohort(0, 32)
    model = Integrated(np.mean(list(ends.values())), source_reference(train)).eval()
    weights = OUT / "selected.pt"
    digest = sha(weights)
    assert digest == json.loads((OUT / "freeze.json").read_bytes())["weights"]
    model.load_state_dict(torch.load(weights, weights_only=True))
    release = Release()
    rows, physical, summary = [], [], {}
    targets = {}
    for ds, clock in CLOCK.items():
        fold = release.read(ds + "/folds.json")[0]
        units = fold["train"]
        directory = CACHE / ds
        manifest = json.loads((directory / "manifest.json").read_bytes())
        assert set(units) == set(manifest["observed_tools"]) and not set(units) & set(
            fold["test"]
        )
        inputs = {
            e["event_id"]: e["tool"]
            for e in release.read(f"{ds}/{clock}/inputs.json")
            if e["tool"] in units
        }
        targets[ds] = {
            r["event_id"]: r["rul_s"]
            for r in release.read(f"{ds}/{clock}/targets.json")["landmarks"]
            if r["event_id"] in inputs and r["rul_valid"]
        }
        for u in units:
            assert sha(directory / (u + ".npz")) == manifest["sha256"][u]
            events = force_events(load_series(directory, [u])[u])
            for view in ("descriptors", "elapsed_only"):
                packets, _ = replay(
                    events,
                    View("physical", "permanent", "F" if view == "descriptors" else ""),
                )
                b = pack([packets], model.fallback)
                out = model.forward_sequence(b)
                gamma = out["gamma"][0]
                torch.testing.assert_close(gamma.sum(-1), torch.ones_like(gamma[:, 0]))
                bounds = quantiles(
                    out["filtered"].log_gamma[0], out["mu"][0], out["sd"][0]
                )
                assert (bounds[:, 1:] >= bounds[:, :-1]).all()
                idx = [i for i, p in enumerate(packets) if p.event in targets[ds]]
                assert all(inputs[packets[i].event] == u for i in idx)
                y = np.array([targets[ds][packets[i].event] for i in idx])
                pred = out["mean"][0, idx].numpy()
                passage = out["passage_mean"][0, idx].numpy()
                assert np.isfinite(pred).all() and np.isfinite(passage).all()
                low, _, high = bounds[idx].numpy().T
                rows.append(
                    dict(
                        dataset=ds,
                        tool=u,
                        view=view,
                        queries=len(idx),
                        neural_mae_s=float(abs(pred - y).mean()),
                        passage_mae_s=float(abs(passage - y).mean()),
                        neural_bias_s=float((pred - y).mean()),
                        coverage90=float(((low <= y) & (y <= high)).mean()),
                    )
                )
        for view in ("descriptors", "elapsed_only"):
            r = [p for p in rows if p["dataset"] == ds and p["view"] == view]
            summary[ds + "/" + view] = dict(
                tools=len(r),
                queries=sum(x["queries"] for x in r),
                **{
                    k: float(np.mean([x[k] for x in r]))
                    for k in (
                        "neural_mae_s",
                        "passage_mae_s",
                        "neural_bias_s",
                        "coverage90",
                    )
                },
            )

    def check(ds, policy, subset, packets, b):
        tool = "T1" if ds == "nonastreda" else "Set01"
        out = model.forward_sequence(b)
        state = model.start_tool(tool)
        for i, p in enumerate(packets):
            state, online = model.step(state, tool, p)
            for k in ("gamma", "mean", "passage_mean"):
                torch.testing.assert_close(
                    online[k], out[k][0, i], atol=0.001, rtol=1e-5
                )
            physical.append(
                dict(
                    dataset=ds,
                    tool=tool,
                    policy=policy,
                    subset=subset,
                    event=p.event,
                    fresh=list(p.readings),
                    neural_s=float(online["mean"]),
                    passage_s=float(online["passage_mean"]),
                    observed_s=targets[ds].get(p.event),
                )
            )

    real_replay(model.fusion, model.fallback, check)
    result = dict(
        artifact_sha256=digest,
        fit="frozen synthetic WP06",
        support=[],
        query_scope="outer fold 0 development tools only",
        operating_conditions="WP06 default zero vector",
        summary=summary,
        per_tool=rows,
        fixture_forwards=physical,
    )
    write_json(ROOT / "artifacts/real-development-check/results.json", result)
    print(json.dumps(summary, indent=2))
    print(
        [
            r
            for r in physical
            if r["policy"] == "feed"
            and r["subset"] == "FIT"
            and r["observed_s"] is not None
        ]
    )


if __name__ == "__main__":
    main()
