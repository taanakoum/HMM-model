"""Independent probability arithmetic on selected outputs and source-only fixture checks."""

import csv
import json
import numpy as np
import torch
from scipy.stats import lognorm
from wp01.acquire import sha, write_json
from wp05.pilot import cohort, source_reference, suites, real_replay
from wp05.replay import replay
from wp05.batch import pack
from .run import OUT
from .model import Integrated, quantiles


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    train, end = cohort(0, 32)
    fb = source_reference(train)
    m = Integrated(np.mean(list(end.values())), fb).eval()
    artifact = sha(OUT / "selected.pt")
    assert artifact == json.loads((OUT / "freeze.json").read_bytes())["weights"]
    m.load_state_dict(torch.load(OUT / "selected.pt", weights_only=True))
    test, end = cohort(2, 12)
    run = json.loads((OUT / "result.json").read_bytes())
    expected = {(r["tool"], r["scenario"], r["head"]): r["mae_s"] for r in run["rows"]}
    rows = []
    for name, v in suites():
        views = [replay(events, v)[0] for events in test.values()]
        b = pack(views, fb)
        out = m.forward_sequence(b)
        for i, (u, ps) in enumerate(zip(test, views)):
            keep = b["query"][i].numpy()
            pi = out["gamma"][i, keep].numpy()
            mu = out["mu"][i, keep].numpy()
            sd = out["sd"][i, keep].numpy()
            neural = (pi * lognorm.mean(sd, scale=100 * np.exp(mu))).sum(-1)
            t = out["q"][i, keep, :-1, :-1].numpy() / 100.0
            passage = (
                pi * np.linalg.solve(-t, np.ones((*pi.shape, 1))).squeeze(-1)
            ).sum(-1)
            target = end[u] - b["times"][i, keep].numpy()
            for head, value in (("mean", neural), ("passage_mean", passage)):
                mae = float(abs(value - target).mean())
                np.testing.assert_allclose(
                    mae, expected.pop((u, name, head)), atol=1e-8
                )
                rows.append(
                    dict(
                        dataset="synthetic_fusion",
                        tool=u,
                        seed=0,
                        fold="wp05_synthetic",
                        arm="F1_" + head,
                        fit_scope="synthetic_train_32",
                        support_scope="empty",
                        query_scope="synthetic_test_12",
                        target_kind="time_to_synthetic_threshold",
                        label_version="rate-v1",
                        clock="elapsed_seconds",
                        source_policy=v.policy,
                        scenario=name,
                        requested_mask=v.subset,
                        realized_mask="|".join(
                            "".join(p.readings) or "-" for p in ps if p.query
                        ),
                        metric="mae",
                        units="seconds",
                        value=mae,
                        artifact_id=artifact,
                    )
                )
    assert not expected
    with (OUT / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    records = []

    def check(ds, policy, subset, packets, b):
        tool = "T1" if ds == "nonastreda" else "Set01"
        state = m.start_tool(tool)
        out = m.forward_sequence(b)
        sources = {}
        for j, p in enumerate(packets):
            state, pred = m.step(state, tool, p)
            for k in ("mean", "passage_mean", "gamma"):
                torch.testing.assert_close(pred[k], out[k][0, j], rtol=1e-5, atol=1e-3)
            sources.update({k: (r.key, r.capture) for k, r in p.readings.items()})
            records.append(
                dict(
                    dataset=ds,
                    tool=tool,
                    event=p.event,
                    time_s=p.time,
                    requested=subset,
                    policy=policy,
                    fresh=list(p.readings),
                    history={
                        k: dict(source=key, age_s=p.time - t)
                        for k, (key, t) in sources.items()
                    },
                    no_new_evidence=not p.readings,
                    assumption="current settings held fixed",
                    calibration=None,
                    target_kind="time_to_observed_dulling"
                    if ds == "nonastreda"
                    else "remaining_recorded_operation",
                    clock="non-gap-v1"
                    if ds == "nonastreda"
                    else "matwi-inclusive-ns-v1",
                    label_version="first_recorded_image_label_dulled_v1"
                    if ds == "nonastreda"
                    else "end_of_recorded_cutting_v1",
                    artifact_id=artifact,
                    **{
                        k: v.tolist() if torch.is_tensor(v) else v
                        for k, v in pred.items()
                        if k not in ("q", "mu", "sd")
                    },
                )
            )

    real_replay(m.fusion, fb, check)
    write_json(
        OUT / "fixture-forward.json",
        dict(
            fit_scope="synthetic_train",
            support_scope=[],
            query_scope=[],
            records=records,
        ),
    )
    print(len(rows), "synthetic scores;", len(records), "source fixture forwards")


if __name__ == "__main__":
    main()
