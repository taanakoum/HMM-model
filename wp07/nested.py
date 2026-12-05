"""Fixed source-development nested selection and calibration check."""

from itertools import combinations
import json
import time

import numpy as np
import torch

from wp01.acquire import sha, write_json
from wp05.replay import View
from wp06.train_real_force import load_dataset, run_fold
from wp06.train_multimodal_history import ThreeWindowModel, multimodal_events, views
from wp06.multimodal_features import OUT as MM
from wp06.run import ROOT
from wp06.lifetime_readout import fit as fit_elapsed

OUT = ROOT / "artifacts/wp07"
CONFIG = ROOT / "configs/wp07.json"
NAMES = ("elapsed", "force", "multimodal")


def weighted_q(groups, p):
    values = np.concatenate(groups)
    weights = np.concatenate(
        [np.full(len(g), 1 / (len(g) * len(groups))) for g in groups]
    )
    order = np.argsort(values)
    return float(values[order][np.searchsorted(np.cumsum(weights[order]), p)])


def log_bounds(row):
    lo, hi = np.log([row["lower_s"], row["upper_s"]])
    assert np.all(hi > lo)
    return (lo + hi) / 2, (hi - lo) / 2


def score(row, scale=None):
    y, m, lo, hi = (
        np.asarray(row[k]) for k in ("observed_s", "mean_s", "lower_s", "upper_s")
    )
    if scale is not None:
        mid, half = log_bounds(row)
        lo, hi = np.exp(mid - half * scale), np.exp(mid + half * scale)
    return dict(
        mae_s=np.mean(abs(m - y)),
        bias_s=np.mean(m - y),
        coverage=np.mean((lo <= y) & (y <= hi)),
        width_s=np.mean(hi - lo),
        interval_score_s=np.mean(
            hi - lo + 20 * np.maximum(lo - y, 0) + 20 * np.maximum(y - hi, 0)
        ),
    )


def elapsed_predictions(fitting, query, s, labels):
    def points(u):
        return [
            (str(e), t, labels[e]) for e, t in zip(s[u].ids, s[u].tau) if e in labels
        ]

    train = {u: np.array([(t, 300, y) for _, t, y in points(u)]) for u in fitting}
    m = fit_elapsed(train, False)
    pred = {}
    for u in query:
        ids, t, y = zip(*points(u))
        mean, lo, hi = m.forecast(np.array(t), 300)
        pred[u] = dict(
            events=list(ids),
            observed_s=list(y),
            mean_s=mean.tolist(),
            lower_s=lo.tolist(),
            upper_s=hi.tolist(),
        )
    return pred


def main():
    begin = time.monotonic()
    deadline = begin + 1200
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    reviewed = MM / "multimodal/result.json"
    source = json.loads(reviewed.read_bytes())
    manifest = MM / "features/manifest.json"
    assert source["feature_manifest_sha256"] == sha(manifest)
    freeze = dict(
        protocol=sha(CONFIG),
        reviewed_predictions=sha(reviewed),
        feature_manifest=sha(manifest),
        code={
            p: sha(ROOT / p)
            for p in (
                "wp07/nested.py",
                "wp06/train_real_force.py",
                "wp06/train_multimodal_history.py",
                "wp06/lifetime_readout.py",
                "wp06/model.py",
                "wp05/replay.py",
            )
        },
    )
    write_json(OUT / "freeze.json", freeze)
    datasets = {}
    for ds in ("nonastreda", "matwi"):
        fold, s, tails, labels = load_dataset(ds)
        events = multimodal_events(ds, s, json.loads(manifest.read_bytes()))
        seq = {
            k: views(events, View("physical", "permanent", mask))
            for k, mask in (("force", "F"), ("multimodal", "FIT"))
        }
        for u in s:
            assert [(p.event, p.time, p.query) for p in seq["force"][u]] == [
                (p.event, p.time, p.query) for p in seq["multimodal"][u]
            ]
        groups = [r["validation"] for r in fold["inner"]]
        runs = {}
        for excluded in [*combinations(range(4), 2), *((i,) for i in range(4))]:
            key = "-".join(map(str, excluded))
            query = sorted(u for i in excluded for u in groups[i])
            fitting = sorted(set(s) - set(query))
            assert not set(fitting) & set(query)
            data = {"elapsed": elapsed_predictions(fitting, query, s, labels)}
            proofs = {}
            for name in ("force", "multimodal"):
                if len(excluded) == 1 and name == "multimodal":
                    f = source["folds"][ds][excluded[0]]
                    path = MM / "multimodal" / f["arms"]["lag"]["checkpoint"]
                else:
                    dest = OUT / "fits" / ds / key / name
                    dest.mkdir(exist_ok=True, parents=True)
                    f = run_fold(
                        ds,
                        key,
                        dict(train=fitting, validation=query),
                        s,
                        tails,
                        labels,
                        deadline,
                        sequences=seq[name],
                        model_class=ThreeWindowModel,
                        destination=dest,
                        protocol=CONFIG,
                        seed=607,
                        arms=("lag",),
                    )
                    path = dest / f["arms"]["lag"]["checkpoint"]
                a = f["arms"]["lag"]
                assert (
                    f["fit"] == fitting
                    and set(f["query"]) == set(query)
                    and sha(path) == a["sha256"]
                )
                data[name] = a["predictions"]
                proofs[name] = dict(
                    path=path.relative_to(ROOT).as_posix(),
                    sha256=a["sha256"],
                    rank16=f["rank16"],
                    threshold=f["rank_tol"],
                )
            for u in query:
                assert all(
                    data[k][u]["events"] == data["elapsed"][u]["events"]
                    and data[k][u]["observed_s"] == data["elapsed"][u]["observed_s"]
                    for k in NAMES
                )
            runs[key] = dict(
                train=fitting, query=query, predictions=data, checkpoints=proofs
            )
            print(ds, key, flush=True)
        rows = {}
        rotations = []
        for i, held in enumerate(groups):
            inner = {name: {} for name in NAMES}
            for j, cal in enumerate(groups):
                if j == i:
                    continue
                run = runs["-".join(map(str, sorted((i, j))))]
                assert set(run["train"]).isdisjoint(held + cal)
                for name in NAMES:
                    inner[name].update({u: run["predictions"][name][u] for u in cal})
            assert all(set(inner[k]) == set(s) - set(held) for k in NAMES)
            means = {
                name: float(np.mean([score(p)["mae_s"] for p in inner[name].values()]))
                for name in NAMES
            }
            pick = min(NAMES, key=means.get)
            ratios = []
            for p in inner["multimodal"].values():
                mid, half = log_bounds(p)
                ratios.append(abs(np.log(p["observed_s"]) - mid) / half)
            scale = weighted_q(ratios, 0.9)
            rotations.append(
                dict(
                    held=held,
                    calibration=list(inner["multimodal"]),
                    scale=scale,
                    inner_mae=means,
                    selected=pick,
                )
            )
            for u in held:
                d = runs[str(i)]["predictions"]
                scores = {k: score(d[k][u]) for k in NAMES}
                scores["selected"] = scores[pick]
                scores["adjusted_multimodal"] = score(d["multimodal"][u], scale)
                rows[u] = scores
        write_json(OUT / f"{ds}-fits.json", runs)
        datasets[ds] = dict(
            rotations=rotations,
            per_tool=rows,
            metrics={
                arm: {
                    k: float(np.mean([r[arm][k] for r in rows.values()]))
                    for k in score(next(iter(inner["elapsed"].values())))
                }
                for arm in next(iter(rows.values()))
            },
            fits_sha256=sha(OUT / f"{ds}-fits.json"),
        )
    if time.monotonic() > deadline:
        raise TimeoutError("WP07 cap exceeded")
    write_json(
        OUT / "result.json",
        dict(
            datasets=datasets,
            freeze=sha(OUT / "freeze.json"),
            wall_s=time.monotonic() - begin,
            outer_unlock=False,
            support=[],
        ),
    )


if __name__ == "__main__":
    main()
