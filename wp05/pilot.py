"""Bounded source-only synthetic learning and frozen-cache integration experiment."""

import copy
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from wp01.acquire import sha, write_json
from wp02.features import fallback_reference, physical_features
from wp04 import cache
from wp04.run import fixtures, RAW
from PIL import Image
from .quality import force_quality, image_quality, report_quality
from .batch import pack, SHAPES
from .fusion import Fusion, distribution, losses
from .replay import Reading, Report, Event, View, SUBSETS, replay, training_view

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/wp05"
CFG = json.loads((ROOT / "configs/wp05.json").read_bytes())


def payload(k, x, mask, quality=None, **kwargs):
    return dict(
        x=x,
        mask=mask,
        quality=np.full(5, np.nan) if quality is None else quality,
        **kwargs,
    )


def cohort(split, count):
    # One fixed synthetic encoder orientation per branch across tools and partitions.
    bases = {
        k: np.random.default_rng(i + 501).normal(size=s).astype("f")
        for i, (k, s) in enumerate(SHAPES.items())
    }
    trajectories = {}
    ends = {}
    for i in range(count):
        tool = f"{split}-{i:02d}"
        rng = np.random.default_rng([1505, split, i])
        rate = (-1 if i % 2 == 0 else 1) + rng.normal(0, 0.12)
        life = 390 - 160 * rate + rng.normal(0, 12)
        events = []
        n = int(rng.integers(12, 19))
        for op in range(1, n + 1):
            t = float(5 * op)
            measured = rate + rng.normal(0, 0.3)
            raw = []
            report = None

            def reading(k, value, sigma):
                shape = SHAPES[k]
                x = (bases[k] * value + rng.normal(0, sigma, shape)).astype("f")
                extra = {}
                if k == "F":
                    extra = dict(
                        axes=np.ones(3, bool),
                        absolute=np.full((3, 8), measured),
                        joint=np.full(12, measured),
                    )
                return Reading(
                    k,
                    f"{tool}/{op}/{k}",
                    t,
                    payload(k, x, np.ones(shape[:-1], bool), **extra),
                )

            if op == 1 or op % 7:
                f = reading("F", measured, 0.25)
                raw.append(f)
                # Fixed deterministic stand-in encoding of a binned force report.
                txt = reading("T", np.sign(measured), 0)
                report = Report(txt.key, (f.key,), {(f.key,): txt})
            if op == 1 or op % 3 == 0:
                raw.append(reading("I", rate + rng.normal(0, 0.4), 0.35))
            events.append(Event(f"{tool}/{op}", op, t, tuple(raw), report))
        trajectories[tool] = events
        ends[tool] = float(life)
    return trajectories, ends


def source_reference(series):
    bank = []
    for events in series.values():
        rows = [
            (e.op, r.payload["absolute"])
            for e in events
            for r in e.raw
            if r.kind == "F"
        ]
        bank.append(
            SimpleNamespace(
                operation=np.array([o for o, _ in rows]),
                absolute=np.stack([a for _, a in rows]),
            )
        )
    return fallback_reference(bank)


def suites(large=False):
    for policy in ("feed", "physical"):
        yield policy + "/natural", View(policy)
        for s in SUBSETS:
            yield policy + "/subset/" + s, View(policy, "permanent", s)
        if large:
            yield policy + "/empty", View(policy, "permanent", "")
            for o in (5, 15):
                for length in (1, 3, 5, 10):
                    for hidden in ("F", "I", "T", "FIT"):
                        yield (
                            f"{policy}/block/{o}/{length}/{hidden}",
                            View(
                                policy,
                                "fixed_block",
                                onset=o,
                                length=length,
                                hidden=hidden,
                            ),
                        )
            for delay in (1, 3, 5):
                yield f"{policy}/delay/{delay}", View(policy, delay=delay)


def prepare(series, ends, view, fb):
    units = list(series)
    views = []
    skips = []
    for u in units:
        trajectory, skip = replay(series[u], view)
        views.append(trajectory)
        skips.append(skip)
    batch = pack(views, fb)
    y = torch.tensor([ends[u] for u in units])[:, None] - batch["times"].float()
    return units, views, skips, batch, y


def evaluate(model, prepared, scenario, protocol, split, rows=None):
    units, views, skips, b, y = prepared
    with torch.no_grad():
        result = model(b)
        mu, sd, mean = distribution(result["direct"])
        scaled = y / 100
        logy = torch.where(b["query"], scaled, 1.0).log()
        nll = (
            logy
            + math.log(100)
            + sd.log()
            + 0.5 * math.log(2 * math.pi)
            + 0.5 * ((logy - mu) / sd).square()
        )
        low, hi = (
            100 * (mu - 1.644853627 * sd).exp(),
            100 * (mu + 1.644853627 * sd).exp(),
        )
        q = b["query"]
        mae = torch.where(q, (mean - y).abs(), 0.0).sum(1) / q.sum(1)
    if rows is not None:
        for i, u in enumerate(units):
            realised = ["".join(p.readings) for p in views[i] if p.query]
            diagnostics = dict(
                nll_s=float(nll[i, q[i]].mean()),
                interval90_width_s=float((hi - low)[i, q[i]].mean()),
                interval90_coverage=float(
                    ((low <= y) & (y <= hi))[i, q[i]].float().mean()
                ),
                near_endpoint_mae_s=float(
                    (mean - y).abs()[i, q[i] & (y[i] <= 100)].mean()
                )
                if (q[i] & (y[i] <= 100)).any()
                else None,
            )
            for metric, value in dict(mae_s=float(mae[i]), **diagnostics).items():
                if value is None:
                    continue
                rows.append(
                    dict(
                        dataset="synthetic_fusion",
                        target_kind="time_to_synthetic_threshold",
                        label_version="rate-v1",
                        clock="elapsed_seconds",
                        fold="wp05_split",
                        tool=u,
                        seed=0,
                        arm=model.arm,
                        fit_scope="synthetic_0",
                        support_scope="empty",
                        query_scope=split,
                        source_policy=protocol.policy,
                        scenario=scenario,
                        requested_mask="|".join(
                            p.requested or "-" for p in views[i] if p.query
                        ),
                        realized_mask="|".join(s or "-" for s in realised),
                        empty_queries=realised.count(""),
                        queries=len(realised),
                        skip_reason="|".join(skips[i]),
                        metric=metric,
                        units="nats"
                        if metric == "nll_s"
                        else "fraction"
                        if "coverage" in metric
                        else "seconds",
                        value=value,
                    )
                )
    # Unreached onsets are explicitly reported and excluded from a block estimate.
    reached = [j for j, s in enumerate(skips) if "onset_not_reached" not in s]
    return float(mae[reached].mean()) if reached else None


def criterion(scores):
    return 0.5 * np.mean(
        [scores[p + "/natural"] for p in ("feed", "physical")]
    ) + 0.5 * np.mean(
        [scores[p + "/subset/" + s] for p in ("feed", "physical") for s in SUBSETS]
    )


def fit(arm, train, ends, validations, fb, deadline):
    torch.manual_seed(0)
    model = Fusion(arm)
    units = list(train)
    model.fit_scales(
        {u: pack([replay(train[u], View("feed"))[0]], fb) for u in units}, units
    )
    dense = [p for n, p in model.named_parameters() if p.ndim >= 2 and "norm" not in n]
    other = [p for p in model.parameters() if id(p) not in {id(a) for a in dense}]
    opt = torch.optim.AdamW(
        [dict(params=dense, weight_decay=0.01), dict(params=other, weight_decay=0.0)],
        lr=0.0003,
    )
    total = CFG["epochs"] * len(units) // 2
    warm = max(1, round(0.05 * total))

    def factor(step):
        return (
            min(1.0, (step + 1) / warm)
            if step < warm
            else 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    best = math.inf
    history = []
    outer = hashlib.sha256(json.dumps(units).encode()).hexdigest()
    inner = hashlib.sha256(json.dumps(validations[0][2][0]).encode()).hexdigest()
    for e in range(CFG["epochs"]):
        model.train()
        order = np.random.default_rng([1505, 0, e]).permutation(units)
        for offset in range(0, len(order), 2):
            if time.monotonic() > deadline:
                raise TimeoutError("WP05 CPU budget expired")
            vs = []
            us = order[offset : offset + 2]
            for u in us:
                view, rng = training_view(0, outer, inner, e, str(u))
                vs.append(replay(train[u], view, rng)[0])
            b = pack(vs, fb)
            y = torch.tensor([ends[u] for u in us])[:, None] - b["times"].float()
            opt.zero_grad()
            loss = losses(model(b), y, b["query"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            scheduler.step()
        model.eval()
        values = {
            k: evaluate(model, pre, k, v, "validation") for k, v, pre in validations
        }
        score = float(criterion(values))
        history.append(score)
        if score < best:
            best = score
            selected = e + 1
            weights = copy.deepcopy(model.state_dict())
        if e + 1 - selected >= 10:
            break
    model.load_state_dict(weights)
    model.eval()
    path = OUT / f"{arm}.pt"
    torch.save(weights, path)
    return model, dict(
        selected_epoch=selected,
        validation_J_s=best,
        validation_curve=history,
        sha256=sha(path),
    )


def real_replay(model, fb, observe=None):
    manifest = json.loads((ROOT / "artifacts/wp04/acceptance.json").read_bytes())
    results = {}
    for ds, s in fixtures():
        objects = {}
        report = None
        for row in manifest["records"]:
            m = row["metadata"]
            if m["dataset"] != ds or not all(m["requested_mask"]):
                continue
            k = {"force": "F", "image": "I", "text": "T"}[m["modality"]]
            path = ROOT / row["path"]
            if sha(path) != row["sha256"]:
                raise ValueError("Changed frozen encoder cache")
            val, mask = cache.load(path.parent, m)
            extra = {}
            if k == "F":
                idx = s["t"] > s["t"][-1] - 8.192
                a, j = physical_features(s["x"][idx], s["t"][idx], s["fs"])
                extra = dict(absolute=a, joint=j, axes=mask.any(1))
                quality = force_quality(s["x"][idx], s["t"][idx], s["fs"])
            elif k == "I":
                base = RAW / (
                    "raw/nonastreda" if ds == "nonastreda" else "extracted/matwi"
                )
                with Image.open(base / s["photo"]["source_id"]) as im:
                    quality = image_quality(im, s["visible"])
            else:
                d = m["details"]
                quality = report_quality(
                    d["report"],
                    m["requested_mask"],
                    d["token_count"],
                    m["dependencies"],
                    [s["force"]["availability_ns"]],
                    m["availability"][1],
                )
            r = Reading(
                k,
                m["dependencies"][0] if k != "T" else m["event_id"] + "/report",
                m["capture"][0],
                payload(k, val, mask, quality, **extra),
            )
            objects[k] = r
            if k == "T":
                keys = tuple(m["dependencies"])
                report = Report(r.key, keys, {keys: r})
        events = sorted(
            [
                Event(
                    s["force"]["event_id"],
                    s["force"]["operation"],
                    s["force"]["tau_s"],
                    (objects["F"],),
                    report,
                ),
                Event(
                    s["photo"]["event_id"],
                    s["photo"]["operation"],
                    s["photo"]["tau_s"],
                    (objects["I"],),
                ),
            ],
            key=lambda e: (e.time, e.op),
        )
        for policy in ("feed", "physical"):
            for subset in ("FIT", "T", ""):
                packets, _ = replay(events, View(policy, "permanent", subset))
                b = pack([packets], fb)
                if observe is not None:
                    observe(ds,policy,subset,packets,b)
                with torch.no_grad():
                    out = model(b)
                if not out["h"].isfinite().all():
                    raise ArithmeticError("Nonfinite real cache forward")
                results[f"{ds}/{policy}/{subset or 'empty'}"] = [
                    "".join(p.readings) for p in packets
                ]
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    start = time.monotonic()
    cpu = time.process_time()
    train, ends = cohort(0, CFG["train_tools"])
    val, ve = cohort(1, CFG["validation_tools"])
    fb = source_reference(train)
    validations = [(k, v, prepare(val, ve, v, fb)) for k, v in suites()]
    models = {}
    info = {}
    for arm in CFG["arms"]:
        models[arm], info[arm] = fit(
            arm, train, ends, validations, fb, start + CFG["wall_budget_s"]
        )
        print(arm, "frozen", info[arm]["selected_epoch"], flush=True)
    freeze = OUT / "freeze.json"
    write_json(
        freeze,
        dict(
            fits=info,
            config_sha256=sha(ROOT / "configs/wp05.json"),
            outages_sha256=sha(ROOT / "configs/outages.yaml"),
        ),
    )
    test, te = cohort(2, CFG["test_tools"])
    rows = []
    summary = {a: {} for a in models}
    for split, series, labels in (("validation", val, ve), ("test", test, te)):
        for k, v in suites(True):
            if time.monotonic() > start + CFG["wall_budget_s"]:
                raise TimeoutError("WP05 evaluation budget expired")
            pre = prepare(series, labels, v, fb)
            for arm, model in models.items():
                value = evaluate(model, pre, k, v, split, rows)
                if split == "test":
                    summary[arm][k] = value
    for r in rows:
        r["artifact_id"] = info[r["arm"]]["sha256"]
    table = OUT / "metrics.csv"
    with table.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    real = real_replay(models["F1"], fb)
    passed = all(
        summary["F0"]["feed/subset/" + s] < summary["F0"]["feed/empty"] for s in "FIT"
    )
    wall = time.monotonic() - start
    write_json(
        OUT / "result.json",
        dict(
            fits=info,
            mae_s=summary,
            single_branch_gate=passed,
            real_source_masks=real,
            rows=len(rows),
            metrics_sha256=sha(table),
            freeze_sha256=sha(freeze),
            fit_scope="synthetic_0",
            support_scope=[],
            query_scope="separate synthetic validation/test",
            wall_s=wall,
            cpu_s=time.process_time() - cpu,
            gpu_s=0,
        ),
    )
    print("Single-branch gate", passed, "elapsed", wall, flush=True)
    if not passed or wall > CFG["wall_budget_s"]:
        raise SystemExit("WP05 CPU gate failed")


if __name__ == "__main__":
    main()
