"""Paired source-development test with exclusion of entire physical tools."""

import json
import time
import numpy as np
import torch

from wp01.acquire import sha, write_json
from wp02.data import CLOCK, Release, load_series
from wp05.batch import pack
from wp05.pilot import cohort, source_reference
from wp05.replay import View, replay
from wp06.model import Integrated, quantiles
from wp06.real_development import CACHE, force_events
from wp06.run import ROOT, OUT
from wp06.lifetime_readout import calibrated_fit, predict

DEST = ROOT / "artifacts/real-development-repair"
PROTOCOL = ROOT / "configs/real-development-repair.json"


@torch.no_grad()
def forecasts(ds, units, model, release):
    directory = CACHE / ds
    manifest = json.loads((directory / "manifest.json").read_bytes())
    assert set(units) == set(manifest["observed_tools"])
    inputs = {
        e["event_id"]: e["tool"]
        for e in release.read(f"{ds}/{CLOCK[ds]}/inputs.json")
        if e["tool"] in units
    }
    forecasts = {}
    for u, s in load_series(directory, units).items():
        assert sha(directory / (u + ".npz")) == manifest["sha256"][u]
        packets, _ = replay(force_events(s), View("physical", "permanent", "F"))
        out = model.forward_sequence(pack([packets], model.fallback))
        q = quantiles(out["filtered"].log_gamma, out["mu"], out["sd"])[0].numpy()
        forecasts[u] = [
            (p.event, p.time, float(m), float(b[0]), float(b[2]))
            for p, m, b in zip(packets, out["mean"][0], q, strict=True)
        ]
    labels = {
        r["event_id"]: r["rul_s"]
        for r in release.read(f"{ds}/{CLOCK[ds]}/targets.json")["landmarks"]
        if r["event_id"] in inputs and r["rul_valid"]
    }
    data, frozen, ids = {}, {}, {}
    for u, points in forecasts.items():
        valid = [p for p in points if p[0] in labels]
        assert all(inputs[p[0]] == u for p in valid)
        data[u] = np.array([(t, m, labels[e]) for e, t, m, _, _ in valid])
        frozen[u] = np.array([(m, lo, hi) for _, _, m, lo, hi in valid]).T
        ids[u] = [p[0] for p in valid]
    return data, frozen, ids


def metrics(pred, y):
    m, lo, hi = pred
    assert np.isfinite(pred).all() and np.all(hi >= lo)
    return dict(
        mae_s=float(abs(m - y).mean()),
        bias_s=float((m - y).mean()),
        coverage90=float(((lo <= y) & (y <= hi)).mean()),
        width90_s=float((hi - lo).mean()),
    )


def main():
    start = time.monotonic()
    torch.set_num_threads(2)
    train, ends = cohort(0, 32)
    model = Integrated(np.mean(list(ends.values())), source_reference(train)).eval()
    weight = sha(OUT / "selected.pt")
    assert weight == json.loads((OUT / "freeze.json").read_bytes())["weights"]
    model.load_state_dict(torch.load(OUT / "selected.pt", weights_only=True))
    release = Release()
    records, refits, folds, summary, paired, lifetimes, predictions = (
        {},
        {},
        {},
        {},
        {},
        {},
        {},
    )
    for ds in CLOCK:
        fold = release.read(ds + "/folds.json")[0]
        units = fold["train"]
        assert set(units).isdisjoint(fold["test"])
        data, base, ids = forecasts(ds, units, model, release)
        lifetimes[ds] = {u: float((d[0, 0] + d[0, 2])) for u, d in data.items()}
        records[ds], folds[ds], predictions[ds] = {}, [], {}
        for rot in fold["inner"]:
            fit_units, query = rot["train"], rot["validation"]
            assert set(fit_units).isdisjoint(query) and set(fit_units + query) == set(
                units
            )
            fits = {
                arm: calibrated_fit({u: data[u] for u in fit_units}, arm == "force")
                for arm in ("elapsed", "force")
            }
            folds[ds].append(dict(query=query, arms=fits))
            for u in query:
                assert u not in records[ds]
                t, m, y = data[u].T
                ps = {
                    "frozen": base[u],
                    **{k: predict(v, t, m) for k, v in fits.items()},
                }
                records[ds][u] = {k: metrics(p, y) for k, p in ps.items()}
                predictions[ds][u] = dict(
                    events=ids[u],
                    elapsed_s=t.tolist(),
                    observed_s=y.tolist(),
                    forecasts={k: np.asarray(p).T.tolist() for k, p in ps.items()},
                )
        assert set(records[ds]) == set(units)
        refits[ds] = {
            k: calibrated_fit(data, k == "force") for k in ("force", "elapsed")
        }
        r = records[ds]
        summary[ds] = {
            a: {
                k: float(np.mean([v[a][k] for v in r.values()]))
                for k in next(iter(r.values()))[a]
            }
            for a in ("frozen", "elapsed", "force")
        }
        paired[ds] = {}
        for a in ("frozen", "elapsed"):
            delta = np.array([v["force"]["mae_s"] - v[a]["mae_s"] for v in r.values()])
            boot = (
                np.random.default_rng(607)
                .choice(delta, (2000, len(delta)), replace=True)
                .mean(1)
            )
            paired[ds][a] = dict(
                delta_mae_s=float(delta.mean()),
                improved=int((delta < 0).sum()),
                tools=len(delta),
                bootstrap95_s=np.quantile(boot, [0.025, 0.975]).tolist(),
            )
    write_json(DEST / "predictions.json", predictions)
    result = dict(
        protocol_sha256=sha(PROTOCOL),
        wp06_sha256=weight,
        wp01_release=release.root.name,
        fit_count=sum(
            len(a["calibration"]) + 1
            for f in folds.values()
            for rot in f
            for a in rot["arms"].values()
        )
        + sum(len(a["calibration"]) + 1 for f in refits.values() for a in f.values()),
        support=[],
        outer_unlock=False,
        fit_and_query="outer fold zero source development only",
        synthetic_training_lifetime_s=[float(v) for v in ends.values()],
        development_lifetimes_s=lifetimes,
        wall_s=time.monotonic() - start,
        summary=summary,
        paired=paired,
        per_tool=records,
        folds=folds,
        refits=refits,
        predictions_sha256=sha(DEST / "predictions.json"),
    )
    write_json(DEST / "result.json", result)
    print(json.dumps([summary, paired, result["fit_count"]], indent=1))


if __name__ == "__main__":
    main()
