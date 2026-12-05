"""Reconstruct sampler decisions and independently score the frozen predictions."""

import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict
import numpy as np
import torch
from scipy.stats import lognorm
from wp01.acquire import sha, write_json
from .fusion import Fusion
from .pilot import CFG, OUT, cohort, prepare, source_reference, suites
from .replay import replay, training_view


def timeline(packets):
    return [
        dict(
            event=p.event,
            operation=p.op,
            tau_s=p.time,
            query=p.query,
            requested=p.requested,
            realized="".join(p.readings),
            sources={m: r.key for m, r in p.readings.items()},
            ancestors=p.ancestry,
        )
        for p in packets
    ]


def main():
    torch.set_num_threads(2)
    freeze = json.loads((OUT / "freeze.json").read_bytes())
    result = json.loads((OUT / "result.json").read_bytes())
    if (
        sha(OUT / "freeze.json") != result["freeze_sha256"]
        or sha(OUT / "metrics.csv") != result["metrics_sha256"]
    ):
        raise ValueError("Frozen results differ")
    stored = {}
    with (OUT / "metrics.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = (r["arm"], r["query_scope"], r["scenario"], r["tool"], r["metric"])
            if key in stored:
                raise ValueError("Duplicate score")
            stored[key] = float(r["value"])
    models = {}
    for arm, s in freeze["fits"].items():
        path = OUT / f"{arm}.pt"
        if sha(path) != s["sha256"]:
            raise ValueError("Checkpoint identity differs")
        model = Fusion(arm)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[arm] = model.eval()
    train, _ = cohort(0, CFG["train_tools"])
    val, ve = cohort(1, CFG["validation_tools"])
    test, te = cohort(2, CFG["test_tools"])
    fb = source_reference(train)
    digest = lambda a: hashlib.sha256(json.dumps(list(a)).encode()).hexdigest()
    outer, inner = digest(train), digest(val)
    path = OUT / "replay.jsonl.gz"
    max_diff = defaultdict(float)
    count = 0
    with gzip.open(path, "wt", encoding="utf8", compresslevel=4) as log:

        def save(record):
            log.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")

        for e in range(
            max(len(s["validation_curve"]) for s in freeze["fits"].values())
        ):
            for u, events in train.items():
                view, rng = training_view(0, outer, inner, e, u)
                start = rng.state()
                p, skip = replay(events, view, rng)
                save(
                    dict(
                        split="train",
                        epoch=e,
                        tool=u,
                        view=asdict(view),
                        sampler_start=start,
                        sampler_end=rng.state(),
                        packets=timeline(p),
                        skipped=skip,
                    )
                )
        for split, series, labels in (("validation", val, ve), ("test", test, te)):
            for scenario, v in suites(True):
                units, views, skips, b, y = prepare(series, labels, v, fb)
                for u, p, skip in zip(units, views, skips):
                    save(
                        dict(
                            split=split,
                            tool=u,
                            scenario=scenario,
                            packets=timeline(p),
                            skipped=skip,
                        )
                    )
                for arm, model in models.items():
                    with torch.no_grad():
                        raw = model(b)["direct"].double().numpy()
                    for i, u in enumerate(units):
                        ix = b["query"][i].numpy()
                        mu, s = raw[i, ix].T
                        sd = 0.05 + 1.95 / (1 + np.exp(-s))
                        actual = labels[u] - b["times"][i, ix].numpy()
                        law = lognorm(s=sd, scale=100 * np.exp(mu))
                        mean = law.mean()
                        low, hi = law.ppf(0.05), law.ppf(0.95)
                        err = abs(mean - actual)
                        near = actual <= 100
                        metrics = dict(
                            mae_s=err.mean(),
                            nll_s=-law.logpdf(actual).mean(),
                            interval90_width_s=(hi - low).mean(),
                            interval90_coverage=(
                                (actual >= low) & (actual <= hi)
                            ).mean(),
                        )
                        if near.any():
                            metrics["near_endpoint_mae_s"] = err[near].mean()
                        for metric, value in metrics.items():
                            expected = stored.pop((arm, split, scenario, u, metric))
                            np.testing.assert_allclose(
                                expected, value, atol=2e-4, rtol=2e-6
                            )
                            max_diff[metric] = max(
                                max_diff[metric], abs(expected - value)
                            )
                            count += 1
                        save(
                            dict(
                                split=split,
                                tool=u,
                                scenario=scenario,
                                arm=arm,
                                artifact_id=freeze["fits"][arm]["sha256"],
                                event_ids=[p.event for p in views[i] if p.query],
                                mu_log_scaled=mu.tolist(),
                                sigma_log=sd.tolist(),
                                remaining_s=actual.tolist(),
                            )
                        )
    if stored:
        raise ValueError("Missing computed scores")
    write_json(
        OUT / "audit.json",
        dict(
            verified_rows=count,
            max_abs_difference=dict(max_diff),
            replay_sha256=sha(path),
            train_units=list(train),
            validation_units=list(val),
            test_units=list(test),
            outer_split_hash=outer,
            inner_split_hash=inner,
        ),
    )
    print("Verified", count, "metric rows.")


if __name__ == "__main__":
    main()
