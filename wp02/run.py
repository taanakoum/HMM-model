"""Run the registered WP02 source-only pilot. No outer-test scoring entry point."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from wp01.acquire import sha, write_json
from .data import CFG, CLOCK, OUT, ROOT, Release, cache_dataset, load_series
from .probes import episode, fit_probe, metrics, support_bias


def subset(items, units):
    return {u: items[u] for u in units}


def select_scores(s, truth):
    idx = np.array([i for i, e in enumerate(s.ids) if e in truth], dtype=int)
    return idx, np.array([truth[s.ids[i]] for i in idx])


def clipped(pred):
    return np.maximum(0, 100 * np.asarray(pred))


def support_packet(ids, label_lookup):
    """Read precisely the listed labels; callers can audit every lookup."""
    return {e: label_lookup[e] for e in ids}


def candidate_models(series, labels, train, val, inner, ds, stage, fit_log):
    tuning = sorted(
        train, key=lambda u: hashlib.sha256(f"0|{ds}|{inner}|{u}".encode()).digest()
    )[:2]
    core = sorted(set(train) - set(tuning))
    models = {}
    penalties = {}

    def fit(units, arm, p, phase):
        m = fit_probe(subset(series, units), subset(labels, units), arm, p)
        fit_log.append(
            dict(
                dataset=ds,
                rotation=inner,
                arm=arm,
                fit_scope=units,
                penalty=p,
                phase=phase,
                support_scope=[],
                query_scope=tuning if phase == "tuning" else val,
            )
        )
        if len(fit_log) > CFG["fit_ceiling"]:
            raise RuntimeError("Registered real ridge fit ceiling exceeded")
        return m

    for arm in CFG["ridge_arms"]:
        choices = []
        for p in CFG["ridge_penalties"]:
            model = fit(core, arm, p, "tuning")
            scores = []
            for u in tuning:
                idx, truth = select_scores(series[u], labels[u])
                pred = model.predict(series[u])
                scores.append(metrics(clipped(pred[idx]), truth)["MAE"])
            choices.append((float(np.mean(scores)), p, model))
        _, p, best = min(choices, key=lambda r: (r[0], r[1]))
        if arm == "usage_rel":
            bias_choices = []
            for b in CFG["bias_penalties"]:
                losses = []
                for u in tuning:
                    s = series[u]
                    truth = labels[u]
                    sup, _, query = episode(s, list(truth))
                    if len(sup) and len(query):
                        prior = best.predict(s)
                        support = s.ids[sup].tolist()
                        bias = support_bias(
                            support,
                            support_packet(support, truth),
                            dict(zip(support, prior[sup], strict=True)),
                            b,
                        )
                        losses.append(
                            metrics(
                                clipped(prior[query] + bias),
                                [truth[e] for e in s.ids[query]],
                            )["MAE"]
                        )
                if losses:
                    bias_choices.append((float(np.mean(losses)), b))
            if not bias_choices:
                raise ValueError("No source pseudo-target tuning episodes for G2")
            bias_penalty = min(bias_choices)[1]
        model = fit(train, arm, p, "refit")
        dest = stage / "models" / ds / f"rotation-{inner}" / (arm + ".npz")
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dest,
            arm=arm,
            fit_scope=train,
            support_scope=[],
            query_scope=val,
            fallback=model.fallback,
            mean=model.scaler.mean,
            scale=model.scaler.scale,
            supported=model.scaler.supported,
            coef=model.coef,
            intercept=model.intercept,
            penalty=p,
        )
        models[arm] = model
        penalties[arm] = dict(ridge=p, artifact_id=sha(dest))
    return (
        models,
        penalties,
        dict(tuning_scope=tuning, tuning_fit_scope=core, bias_penalty=bias_penalty),
    )


def score_rows(
    stage,
    ds,
    fold,
    u,
    arm,
    family,
    ids,
    idx,
    s,
    truth,
    pred,
    train,
    meta,
    artifact,
    scoped_support=(),
):
    number = metrics(pred, truth)
    masks = [
        "".join(
            x
            for x, present in (
                ("F", bool(s.force_hash[i])),
                ("I", bool(s.image_hash[i])),
            )
            if present
        )
        or "empty"
        for i in idx
    ]
    base = dict(
        dataset=ds,
        target_kind=meta["target_kind"],
        clock=CLOCK[ds],
        label_version=meta["endpoint_rule"],
        fold=f"outer0/source-rotation{fold}",
        tool=u,
        seed=0,
        arm=arm,
        fit_scope=train,
        support_scope=list(scoped_support),
        query_scope=ids,
        source_policy="as_acquired",
        requested_mask="FI",
        realized_mask=sorted(set(masks)),
        artifact_ids=[CFG["wp01_release"], artifact],
        predictions_s=np.asarray(pred).tolist(),
        true_s=np.asarray(truth).tolist(),
        realized_mask_per_query=masks,
    )
    path = stage / family / ds / str(fold) / u / (arm + ".json")
    write_json(
        path,
        dict(
            **base,
            metrics=[
                dict(metric=k, units="s^2" if k == "MSE" else "s", value=v)
                for k, v in number.items()
            ],
        ),
    )
    return dict(tool=u, rotation=fold, arm=arm, **number)


def trends(series, labels):
    rows = []
    for u, s in series.items():
        idx, y = select_scores(s, labels[u])
        f = s.absolute[idx, 2, 1]
        valid = np.isfinite(f)
        corr = None
        if valid.sum() >= 3 and f[valid].std() > 0 and y[valid].std() > 0:
            corr = float(np.corrcoef(f[valid], y[valid])[0, 1])
        rows.append(
            dict(
                tool=u,
                observations=int(valid.sum()),
                mean_log_rms_fz=float(f[valid].mean()) if valid.any() else None,
                within_tool_correlation_rul=corr,
                mean_remaining_s=float(y.mean()),
            )
        )
    return rows


def tidy_metrics(folder):
    """Attach each per-tool metric to its complete information-scope record."""
    output = folder / "metrics.csv"
    with output.open("w", encoding="utf8", newline="") as stream:
        writer = None
        for p in sorted(folder.glob("*/*/*.json")):
            result = json.loads(p.read_bytes())
            if "metrics" not in result:
                continue
            keys = (
                "dataset",
                "target_kind",
                "clock",
                "label_version",
                "fold",
                "tool",
                "seed",
                "arm",
                "fit_scope",
                "support_scope",
                "query_scope",
                "source_policy",
                "requested_mask",
                "realized_mask",
                "artifact_ids",
            )
            meta = {
                k: json.dumps(result[k], separators=(",", ":"))
                if isinstance(result[k], list)
                else result[k]
                for k in keys
            }
            for metric in result["metrics"]:
                row = {**meta, **metric}
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)


def paired_delta(rows, reference):
    base = {r["tool"]: r["MAE"] for r in reference}
    differences = np.asarray([r["MAE"] - base[r["tool"]] for r in rows])
    indices = np.random.default_rng(0).integers(
        len(differences), size=(1000, len(differences))
    )
    return dict(
        mean_s=float(differences.mean()),
        percentile_95_s=np.quantile(
            differences[indices].mean(axis=1), [0.025, 0.975]
        ).tolist(),
        tools=len(differences),
        replicates=1000,
    )


def run_dataset(release, ds, directory, folds, stage, fit_log, limit_at):
    series = load_series(directory, folds["train"])
    by_id = {e: u for u, s in series.items() for e in s.ids}
    labels = {u: {} for u in series}
    raw = release.read(f"{ds}/{CLOCK[ds]}/targets.json")
    for row in raw["landmarks"]:
        e = row["event_id"]
        if e in by_id and row["rul_valid"]:
            labels[by_id[e]][e] = row["rul_s"]
    meta = {
        k: next(t for t in raw["tails"] if t["tool"] == folds["train"][0])[k]
        for k in ("target_kind", "endpoint_rule")
    }
    del raw
    all_rows, matched, exposed, coverage = [], [], [], []
    for i, rotation in enumerate(folds["inner"]):
        if time.monotonic() > limit_at:
            raise TimeoutError("WP02 CPU budget exhausted")
        train, val = rotation["train"], rotation["validation"]
        if (
            set(train) & set(val)
            or set(train + val) != set(folds["train"])
            or set(train + val) & set(folds["test"])
        ):
            raise ValueError("Scope overlap in grouped source rotation")
        models, params, tuning = candidate_models(
            series, labels, train, val, i, ds, stage, fit_log
        )
        mean_rul = np.mean([np.mean(list(labels[u].values())) for u in train])
        lives = []
        for u in train:
            idx, y = select_scores(series[u], labels[u])
            lives.append(float(series[u].tau[idx[0]] + y[0]))
        life = np.mean(lives)
        priors = dict(
            mean_rul_s=float(mean_rul),
            mean_lifetime_s=float(life),
            fit_scope=train,
            support_scope=[],
            query_scope=val,
        )
        prior_path = stage / "models" / ds / f"rotation-{i}" / "priors.json"
        write_json(prior_path, priors)
        write_json(
            prior_path.with_name("selection.json"),
            dict(
                **tuning,
                selected=params,
                fit_scope=train,
                support_scope=[],
                query_scope=val,
            ),
        )
        for u in val:
            s = series[u]
            pred = {arm: m.predict(s) for arm, m in models.items()}
            pred["constant"] = np.full(len(s.ids), mean_rul / 100)
            pred["usage_lifetime"] = (life - s.tau) / 100
            idx, y = select_scores(s, labels[u])
            for arm, p in pred.items():
                artifact = (
                    params[arm]["artifact_id"] if arm in params else sha(prior_path)
                )
                all_rows.append(
                    score_rows(
                        stage,
                        ds,
                        i,
                        u,
                        arm,
                        "source_validation/all",
                        s.ids[idx].tolist(),
                        idx,
                        s,
                        y,
                        clipped(p[idx]),
                        train,
                        meta,
                        artifact,
                    )
                )
            a, emb, b = episode(s, list(labels[u]))
            record = dict(
                tool=u,
                rotation=i,
                fit_scope=train,
                support_scope=s.ids[a].tolist(),
                embargo=s.ids[emb].tolist(),
                query_scope=s.ids[b].tolist(),
                eligible=bool(len(a) and len(b)),
                requested_mask="FI",
                operations=dict(
                    support=s.operation[a].tolist(),
                    embargo=s.operation[emb].tolist(),
                    query=s.operation[b].tolist(),
                ),
            )
            coverage.append(record)
            if not record["eligible"]:
                continue
            query_ids = s.ids[b].tolist()
            truth = [labels[u][e] for e in query_ids]
            for arm, base in (("G0-ABS", "usage_abs"), ("G0-REL", "usage_rel")):
                matched.append(
                    score_rows(
                        stage,
                        ds,
                        i,
                        u,
                        arm,
                        "diagnostic/strict_matched",
                        query_ids,
                        b,
                        s,
                        truth,
                        clipped(pred[base][b]),
                        train,
                        meta,
                        params[base]["artifact_id"],
                    )
                )
            support = s.ids[a].tolist()
            permitted = support_packet(support, labels[u])
            bias = support_bias(
                support,
                permitted,
                dict(zip(support, pred["usage_rel"][a], strict=True)),
                tuning["bias_penalty"],
            )
            # Re-run the frozen source readout. The single target-specific parameter is this scalar.
            g2 = clipped(models["usage_rel"].predict(s)[b] + bias)
            e = s.ids[a[0]]
            inferred_endpoint = s.tau[a[0]] + permitted[e]
            oracle = np.maximum(inferred_endpoint - s.tau[b], 0)
            if np.max(abs(oracle - truth)) > 1e-7:
                raise ValueError("Inconsistent support/query target clocks")
            adaptation = (
                stage
                / "diagnostic/target_exposed"
                / ds
                / str(i)
                / u
                / "adaptation.json"
            )
            write_json(
                adaptation,
                dict(
                    fit_scope=train,
                    support_scope=s.ids[a].tolist(),
                    query_scope=query_ids,
                    scalar_bias_y=float(bias),
                    penalty=tuning["bias_penalty"],
                    oracle_support_id=e,
                    source_model=params["usage_rel"]["artifact_id"],
                ),
            )
            for arm, p, used in (("G2", g2, s.ids[a]), ("G3_ORACLE", oracle, [e])):
                exposed.append(
                    score_rows(
                        stage,
                        ds,
                        i,
                        u,
                        arm,
                        "diagnostic/target_exposed",
                        query_ids,
                        b,
                        s,
                        truth,
                        p,
                        train,
                        meta,
                        sha(adaptation),
                        used,
                    )
                )
    for family, rows in (
        ("source_validation/all", all_rows),
        ("diagnostic/strict_matched", matched),
        ("diagnostic/target_exposed", exposed),
    ):
        for r in rows:
            if family.startswith("diagnostic"):
                base = next(
                    g
                    for g in matched
                    if g["arm"] == "G0-REL" and g["tool"] == r["tool"]
                )
                r["paired_MAE_minus_G0_REL_s"] = r["MAE"] - base["MAE"]
        summary = {}
        for arm in sorted({r["arm"] for r in rows}):
            subset_rows = [r for r in rows if r["arm"] == arm]
            reference = [
                r
                for r in (all_rows if family == "source_validation/all" else matched)
                if r["arm"]
                == ("usage_context" if family == "source_validation/all" else "G0-REL")
            ]
            summary[arm] = dict(
                tools=len(subset_rows),
                MAE_s=float(np.mean([r["MAE"] for r in subset_rows])),
                RMSE_s=float(np.sqrt(np.mean([r["MSE"] for r in subset_rows]))),
                signed_bias_s=float(np.mean([r["signed_bias"] for r in subset_rows])),
                paired_delta=paired_delta(subset_rows, reference),
            )
        write_json(
            stage / family / ds / "summary.json",
            dict(
                dataset=ds,
                **meta,
                clock=CLOCK[ds],
                fit_scope="per-rotation sources",
                support_scope="per-arm files"
                if family.endswith("target_exposed")
                else [],
                query_scope=folds["train"],
                per_tool=rows,
                equal_tool=summary,
            ),
        )
        tidy_metrics(stage / family / ds)
    write_json(
        stage / "diagnostic" / ds / "coverage.json",
        dict(
            fit_scope="per rotation",
            support_scope="declared in rows",
            query_scope=folds["train"],
            rows=coverage,
            eligible=sum(r["eligible"] for r in coverage),
            total=len(coverage),
        ),
    )
    write_json(
        stage / "source_validation/all" / ds / "trends.json",
        dict(
            fit_scope=[],
            support_scope=[],
            query_scope=folds["train"],
            field="Fz log RMS",
            rows=trends(series, labels),
        ),
    )


def run(raw):
    start = time.monotonic()
    limit = start + CFG["wall_budget_s"]
    release = Release()
    fit_log = []
    code = {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    config_hash = sha(ROOT / "configs/wp02.json")
    run_id = hashlib.sha256(
        json.dumps([code, config_hash], sort_keys=True).encode()
    ).hexdigest()
    OUT.mkdir(exist_ok=True, parents=True)
    with (
        tempfile.TemporaryDirectory(dir=OUT, prefix="stage-") as tmp,
        threadpool_limits(limits=CFG["threads"]),
    ):
        stage = Path(tmp)
        cache = {}
        for ds in CLOCK:
            directory, folds = cache_dataset(release, ds, raw, limit)
            cache[ds] = sha(directory / "manifest.json")
            run_dataset(release, ds, directory, folds, stage, fit_log, limit)
        from .controls import run_controls

        run_controls(stage)
        if time.monotonic() > limit:
            raise TimeoutError("Registered WP02 budget exhausted")
        write_json(
            stage / "fits.json",
            dict(
                fit_scope="enumerated",
                support_scope=[],
                query_scope="source validation",
                rows=fit_log,
            ),
        )
        files = {
            p.relative_to(stage).as_posix(): sha(p)
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        }
        write_json(
            stage / "manifest.json",
            dict(
                run_id=run_id,
                code=code,
                config_hash=config_hash,
                fit_scope="grouped source tools",
                support_scope="source pseudo-targets in named diagnostics only",
                query_scope="outer0 train only",
                feature_manifests=cache,
                ridge_fits=len(fit_log),
                files=files,
            ),
        )
        dest = OUT / "runs" / run_id
        dest.parent.mkdir(exist_ok=True)
        if dest.exists():
            verify_manifest(dest, files)
        else:
            os.replace(stage, dest)
        write_json(
            OUT / "CURRENT.json",
            dict(
                run=run_id,
                manifest_sha256=sha(dest / "manifest.json"),
                fit_scope="source only",
                support_scope="diagnostic only",
                query_scope="source pseudo-targets",
                wall_s=time.monotonic() - start,
            ),
        )
    print(
        f"WP02 {run_id}: {len(fit_log)} real ridge fits, {time.monotonic() - start:.1f} seconds"
    )


def verify_manifest(dest, expected):
    actual = json.loads((dest / "manifest.json").read_bytes())["files"]
    if actual != expected or any(sha(dest / k) != v for k, v in expected.items()):
        raise ValueError("Prior run with this identity contains incompatible artifacts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("D:/Project14/data"))
    run(parser.parse_args().data)
