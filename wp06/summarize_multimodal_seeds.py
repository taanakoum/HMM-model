"""Summarize two paired seeds, retaining the physical tool as the sampling unit."""

import json

import numpy as np

from wp01.acquire import write_json
from wp06.audit_multimodal_history import paired
from wp06.multimodal_features import OUT


def read(path):
    return json.loads(path.read_bytes())


def main():
    roots = [OUT, OUT / "seed608"]
    metrics = [
        {
            family: read(root / family / "metrics.json")
            for family in ("force", "multimodal")
        }
        for root in roots
    ]
    comparisons = [read(root / "comparison.json") for root in roots]
    result = {}
    for ds in comparisons[0]:
        units = list(metrics[0]["force"][ds]["per_tool"])
        summary = {}
        values = {}
        for family in ("force", "multimodal"):
            for arm in ("no_lag", "lag"):
                key = family + "_" + arm
                arrays = []
                for seed in metrics:
                    data = seed[family][ds]["per_tool"]
                    assert set(data) == set(units)
                    arrays.append([data[u][arm]["mae_s"] for u in units])
                values[key] = np.mean(arrays, axis=0)
                summary[key] = dict(
                    seed_mae_s=np.mean(arrays, axis=1).tolist(),
                    mean_mae_s=float(values[key].mean()),
                    coverage90=float(
                        np.mean(
                            [
                                s[family][ds]["summary"][arm]["coverage90"]
                                for s in metrics
                            ]
                        )
                    ),
                    width_s=float(
                        np.mean(
                            [s[family][ds]["summary"][arm]["width_s"] for s in metrics]
                        )
                    ),
                )
        result[ds] = dict(
            queries=comparisons[0][ds]["queries"],
            tools=len(units),
            arms=summary,
            multimodal_minus_force=paired(
                values["multimodal_lag"] - values["force_lag"]
            ),
            history_in_multimodal=paired(
                values["multimodal_lag"] - values["multimodal_no_lag"]
            ),
            history_in_force=paired(values["force_lag"] - values["force_no_lag"]),
            removal_minus_full_s={
                k: float(
                    np.mean([c[ds]["removal_minus_full_s"][k] for c in comparisons])
                )
                for k in ("no_image", "no_report")
            },
            block={
                k: {
                    field: float(
                        np.mean([c[ds]["block"][k][field] for c in comparisons])
                    )
                    for field in ("natural_mae_s", "outage_mae_s")
                }
                for k in ("during", "recovery")
            },
        )
    write_json(OUT / "paired-seeds.json", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
