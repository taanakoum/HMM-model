"""Independent paired score aggregation on common real development landmarks."""

import json
import numpy as np

from wp01.acquire import write_json, sha
from wp02.data import CLOCK
from wp06.multimodal_features import OUT, CONFIG, canonical


def paired(values):
    values = np.array(values)
    samples = np.random.default_rng(607).choice(values, (2000, len(values))).mean(1)
    return dict(
        delta_s=float(values.mean()),
        improved=int((values < 0).sum()),
        tools=len(values),
        bootstrap95_s=np.quantile(samples, [0.025, 0.975]).tolist(),
    )


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(607, 608), default=607)
    seed = parser.parse_args().seed
    root = OUT if seed == 607 else OUT / "seed608"
    protocol = (
        CONFIG
        if seed == 607
        else CONFIG.with_name("real-multimodal-history-seed608.json")
    )
    families = {
        key: json.loads((root / key / "result.json").read_bytes())
        for key in ("force", "multimodal")
    }
    assert all(
        r["protocol_sha256"] == sha(protocol)
        and not r["outer_unlock"]
        and r["support"] == []
        for r in families.values()
    )
    output = {}
    for ds in CLOCK:
        operations = {
            e["event_id"]: e["operation"] for es in canonical(ds).values() for e in es
        }
        errors = {}
        block = {k: [] for k in ("during", "recovery")}
        missing = {"no_image": [], "no_report": []}
        total = 0
        for force, multi in zip(
            families["force"]["folds"][ds],
            families["multimodal"]["folds"][ds],
            strict=True,
        ):
            assert force["fit"] == multi["fit"] and force["query"] == multi["query"]
            for u in force["query"]:
                assert u not in errors
                row = {}
                ref = force["arms"]["no_lag"]["predictions"][u]
                ids = ref["events"]
                y = np.asarray(ref["observed_s"])
                total += len(y)
                for family, f in (("force", force), ("multimodal", multi)):
                    for arm, a in f["arms"].items():
                        p = a["predictions"][u]
                        assert (
                            p["events"] == ids and p["observed_s"] == ref["observed_s"]
                        )
                        row[family + "_" + arm] = np.abs(
                            np.array(p["mean_s"]) - y
                        ).mean()
                errors[u] = row
                arm = multi["arms"]["lag"]
                natural = np.array(arm["predictions"][u]["mean_s"])
                for name in missing:
                    forecast = np.array([arm["scenarios"][name][u][i] for i in ids])
                    missing[name].append(
                        float(np.mean(abs(forecast - y) - abs(natural - y)))
                    )
                block_pred = np.array(
                    [arm["scenarios"]["block_11_15"][u][i] for i in ids]
                )
                ops = np.array([operations[i] for i in ids])
                for k, mask in (
                    ("during", (ops >= 11) & (ops <= 15)),
                    ("recovery", (ops >= 16) & (ops <= 18)),
                ):
                    if mask.any():
                        block[k].append(
                            dict(
                                tool=u,
                                queries=int(mask.sum()),
                                natural=float(abs(natural - y)[mask].mean()),
                                outage=float(abs(block_pred - y)[mask].mean()),
                            )
                        )
        output[ds] = dict(
            queries=total,
            tools=len(errors),
            mae_s={
                k: float(np.mean([e[k] for e in errors.values()]))
                for k in next(iter(errors.values()))
            },
            force_lag=paired(
                [e["force_lag"] - e["force_no_lag"] for e in errors.values()]
            ),
            multimodal_lag=paired(
                [e["multimodal_lag"] - e["multimodal_no_lag"] for e in errors.values()]
            ),
            multimodal_minus_force_lag=paired(
                [e["multimodal_lag"] - e["force_lag"] for e in errors.values()]
            ),
            removal_minus_full_s={k: np.mean(v) for k, v in missing.items()},
            block={
                k: dict(
                    tools=len(v),
                    queries=sum(p["queries"] for p in v),
                    natural_mae_s=np.mean([p["natural"] for p in v]),
                    outage_mae_s=np.mean([p["outage"] for p in v]),
                )
                for k, v in block.items()
            },
        )
    write_json(root / "comparison.json", output)
    print(json.dumps(output, indent=1))


if __name__ == "__main__":
    main()
