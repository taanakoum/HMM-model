"""Audit development data identities, nesting, weights, late-life errors and interval scoring."""

import json
from collections import Counter, defaultdict

import numpy as np
import torch

from wp01.acquire import sha, write_json
from wp02.data import CLOCK, Release
from wp05.batch import pack
from wp05.replay import View
from wp06.train_multimodal_history import multimodal_events, views
from wp06.multimodal_features import OUT as MM
from wp06.train_real_force import load_dataset
from wp06.run import ROOT
from .nested import CONFIG, OUT, NAMES


def read(p):
    return json.loads(p.read_bytes())


def preprocessing():
    out = {}
    manifest = read(MM / "features/manifest.json")
    for ds in CLOCK:
        fold, s, tails, labels = load_dataset(ds)
        units = fold["train"]
        ev = multimodal_events(ds, s, manifest)
        view = views(ev, View("physical"))
        counters = Counter()
        owners = defaultdict(set)
        for u in units:
            counters["force_at_pass"] += sum(bool(h) for h in s[u].force_hash)
            counters["pass_ends"] += len(s[u].ids)
            for p in view[u]:
                counters["packets"] += 1
                counters["interaction_eligible"] += int(p.interaction)
                for k, r in p.readings.items():
                    counters[k] += 1
                    counters["known_quality_coordinates"] += int(
                        np.isfinite(r.payload["quality"]).sum()
                    )
                    counters["quality_coordinates"] += r.payload["quality"].size
                    if k in "FI":
                        owners[k, r.key].add(u)
                    if k == "T":
                        assert p.ancestry[k] == p.ancestry["F"]
            assert all(np.diff([p.time for p in view[u]]) >= 0)
        c = np.stack([s[u].context for u in units])
        clocks = {}
        if ds == "nonastreda":
            second = Release().read("nonastreda/non-recorded-v1/targets.json")
            clocks = {
                r["tool"]: tails[r["tool"]]["endpoint_s"] - r["endpoint_s"]
                for r in second["tails"]
                if r["tool"] in units
            }
        out[ds] = dict(
            counts=dict(counters),
            positive_landmarks=len(labels),
            tools=len(units),
            cross_tool_acquisition_hashes=sum(len(v) > 1 for v in owners.values()),
            context_distinct=[len(np.unique(col[np.isfinite(col)])) for col in c.T],
            gap_aware_minus_recorded_endpoint_s=clocks,
        )
    write_json(OUT / "preprocessing.json", out)
    return out


def stats(p, scale=1):
    y, m, l, h = [
        np.array(p[k]) for k in ("observed_s", "mean_s", "lower_s", "upper_s")
    ]
    mid = np.sqrt(l * h)
    ratio = (h / l) ** (0.5 * scale)
    lo, hi = mid / ratio, mid * ratio
    return dict(
        mae_s=float(np.mean(abs(y - m))),
        bias_s=float(np.mean(m - y)),
        coverage=float(np.mean((lo <= y) & (y <= hi))),
        width_s=float(np.mean(hi - lo)),
        interval_score_s=float(
            np.mean(hi - lo + 20 * np.maximum(lo - y, 0) + 20 * np.maximum(y - hi, 0))
        ),
    )


def paired(d):
    d = np.array(d)
    b = np.random.default_rng(707).choice(d, (5000, len(d))).mean(1)
    return dict(
        change_s=float(d.mean()),
        improved=int((d < 0).sum()),
        tool_bootstrap95_s=np.quantile(b, [0.025, 0.975]).tolist(),
    )


def audit():
    preprocessing()
    res = read(OUT / "result.json")
    freeze = read(OUT / "freeze.json")
    assert res["freeze"] == sha(OUT / "freeze.json") and freeze["protocol"] == sha(
        CONFIG
    )
    assert all(sha(ROOT / p) == h for p, h in freeze["code"].items())
    assert sha(MM / "multimodal/result.json") == freeze["reviewed_predictions"]
    assert res["support"] == [] and not res["outer_unlock"]
    report = {}
    for ds, r in res["datasets"].items():
        split, series, tails, labels = load_dataset(ds)
        units = set(split["train"])
        groups = [set(v["validation"]) for v in split["inner"]]
        file = OUT / f"{ds}-fits.json"
        assert sha(file) == r["fits_sha256"]
        runs = read(file)
        assert len(runs) == 10
        for key, run in runs.items():
            held = set.union(*(groups[int(i)] for i in key.split("-")))
            assert set(run["train"]) == units - held and set(run["query"]) == held
            for a, proof in run["checkpoints"].items():
                p = ROOT / proof["path"]
                assert sha(p) == proof["sha256"]
                ck = torch.load(p, weights_only=True, map_location="cpu")
                assert set(ck["basis"]["fit_scope"]) == set(ck["fit"]) == units - held
                assert (
                    set(
                        ck["weights"][
                            "core.fusion.adapters.scales.physical._extra_state"
                        ]
                    )
                    == units - held
                )
            for a in NAMES:
                for u, p in run["predictions"][a].items():
                    ids = [e for e in series[u].ids if e in labels]
                    assert p["events"] == ids
                    np.testing.assert_array_equal(
                        p["observed_s"], [labels[e] for e in ids]
                    )
        by_stage = defaultdict(list)
        end_checks = []
        check = 0
        for i, (held, rot) in enumerate(zip(groups, r["rotations"])):
            assert held == set(rot["held"]) and units - held == set(rot["calibration"])
            scores = {a: [] for a in NAMES}
            mass = []
            for j, cal in enumerate(groups):
                if i == j:
                    continue
                pred = runs["-".join(map(str, sorted((i, j))))]["predictions"]
                for u in cal:
                    for a in NAMES:
                        scores[a].append(stats(pred[a][u])["mae_s"])
                    p = pred["multimodal"][u]
                    y, l, h = (
                        np.asarray(p[k]) for k in ("observed_s", "lower_s", "upper_s")
                    )
                    vals = np.abs(np.log(y / np.sqrt(l * h))) / (0.5 * np.log(h / l))
                    mass.extend((v, 1 / (len(units - held) * len(vals))) for v in vals)
            total = 0
            for v, w in sorted(mass):
                total += w
                if total >= 0.9:
                    break
            np.testing.assert_allclose(v, rot["scale"], rtol=1e-10)
            pick = min(NAMES, key=lambda a: np.mean(scores[a]))
            assert pick == rot["selected"]
            for u in held:
                rows = runs[str(i)]["predictions"]
                for name, reported in r["per_tool"][u].items():
                    arm = (
                        pick
                        if name == "selected"
                        else "multimodal"
                        if name == "adjusted_multimodal"
                        else name
                    )
                    indep = stats(
                        rows[arm][u],
                        rot["scale"] if name == "adjusted_multimodal" else 1,
                    )
                    for k in reported:
                        np.testing.assert_allclose(
                            indep[k], reported[k], rtol=1e-11, atol=1e-10
                        )
                    check += 1
                p = rows["multimodal"][u]
                y = np.array(p["observed_s"])
                m = np.array(p["mean_s"])
                used = 1 - y / tails[u]["endpoint_s"]
                near = y <= 300
                end_checks.append(
                    dict(
                        tool=u,
                        last_mean_s=float(m[-1]),
                        last_observed_s=float(y[-1]),
                        last_lower_s=float(p["lower_s"][-1]),
                        near_count=int(near.sum()),
                        near_predicted_within_300=int((m[near] <= 300).sum()),
                        early_alarms=int(((m <= 300) & ~near).sum()),
                        early_count=int((~near).sum()),
                    )
                )
                for name, keep in (
                    ("first_third", used < 1 / 3),
                    ("middle_third", (used >= 1 / 3) & (used < 2 / 3)),
                    ("last_third", used >= 2 / 3),
                ):
                    if keep.any():
                        by_stage[name].append(
                            (
                                float(abs(m - y)[keep].mean()),
                                float((m - y)[keep].mean()),
                            )
                        )
        rows = r["per_tool"]
        shifts = {
            a: paired([p[a]["mae_s"] - p["elapsed"]["mae_s"] for p in rows.values()])
            for a in ("selected", "multimodal", "force")
        }
        diffs = {
            u: p["multimodal"]["mae_s"] - p["elapsed"]["mae_s"] for u, p in rows.items()
        }
        old_force = read(MM / "force/metrics.json")[ds]["per_tool"]
        report[ds] = dict(
            checked_tool_arms=check,
            final_positive=end_checks,
            clock_matched_force_minus_previous_s=paired(
                [rows[u]["force"]["mae_s"] - old_force[u]["lag"]["mae_s"] for u in rows]
            ),
            versus_elapsed=shifts,
            stage={k: np.mean(v, axis=0).tolist() for k, v in by_stage.items()},
            largest_deterioration_vs_elapsed=sorted(diffs.items(), key=lambda t: -t[1])[
                :3
            ],
            raw_coverage_range=[
                min(p["multimodal"]["coverage"] for p in rows.values()),
                max(p["multimodal"]["coverage"] for p in rows.values()),
            ],
            adjusted_coverage_range=[
                min(p["adjusted_multimodal"]["coverage"] for p in rows.values()),
                max(p["adjusted_multimodal"]["coverage"] for p in rows.values()),
            ],
        )
    write_json(OUT / "audit.json", report)


if __name__ == "__main__":
    audit()
