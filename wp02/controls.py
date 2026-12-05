"""Synthetic offset, no-shift and changing-slope controls using the production probe."""

import numpy as np

from wp01.acquire import write_json
from .data import CFG, Series
from .probes import fit_probe, metrics


def toy(u, offset, slope, rng):
    op = np.arange(1, 25)
    tau = np.cumsum(rng.uniform(0.85, 1.15, len(op)))
    absolute = np.full((len(op), 3, 8), np.nan)
    absolute[:, 0, 1] = offset + slope * tau + 0.003 * rng.normal(size=len(op))
    ids = np.array([f"{u}/{i}" for i in op])
    s = Series(
        ids,
        op,
        tau,
        absolute,
        np.full((len(op), 12), np.nan),
        np.full((len(op), 19), np.nan),
        ids.copy(),
        np.full(len(op), ""),
        np.full(len(op), -1),
        np.zeros(6),
    )
    return s, dict(zip(ids, 30 - tau, strict=True))


def run_controls(stage):
    report = []
    for seed in CFG["toy_seeds"]:
        rng = np.random.default_rng(seed)
        series = {}
        labels = {}
        for j in range(6):
            u = f"train-{j}"
            series[u], labels[u] = toy(u, rng.normal(0, 0.15), 0.07, rng)
        models = {
            arm: fit_probe(series, labels, arm, 0.01)
            for arm in ("force_abs", "force_rel")
        }
        for u in ("sim-A", "sim-B"):
            noise_seed = int(rng.integers(2**31))
            for name, offset, slope in (
                ("stable_shift", 2, 0.07),
                ("no_shift", 0, 0.07),
                ("changing_slope", 0, 0.18),
            ):
                s, truth = toy(u, offset, slope, np.random.default_rng(noise_seed))
                query = s.operation >= 13
                for arm, model in models.items():
                    pred = np.maximum(0, 100 * model.predict(s)[query])
                    result = metrics(pred, [truth[e] for e in s.ids[query]])
                    report.append(
                        dict(
                            dataset="synthetic_force_shift",
                            target_kind="simulated_endpoint",
                            clock="simulated_seconds",
                            label_version="fixed_30s_v1",
                            fold="synthetic",
                            seed=seed,
                            tool=u,
                            arm=arm,
                            scenario=name,
                            fit_scope=list(model.units),
                            support_scope=[],
                            query_scope=s.ids[query].tolist(),
                            source_policy="synthetic",
                            requested_mask="F",
                            realized_mask="F",
                            metric="MAE",
                            units="s",
                            value=result["MAE"],
                            artifact_ids=["wp02-toy-v1"],
                        )
                    )
    write_json(
        stage / "synthetic/controls.json",
        dict(
            fit_scope="synthetic train only",
            support_scope=[],
            query_scope=["sim-A", "sim-B"],
            rows=report,
            training_fits=2 * len(CFG["toy_seeds"]),
        ),
    )
