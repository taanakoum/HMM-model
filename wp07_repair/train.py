"""Source-only matched repair fits for the registered A0/A1/A2 architectures."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from wp01.acquire import sha, write_json
from wp02.features import fallback_reference
from wp05.batch import pack
from wp05.fusion import Fusion, losses, distribution
from wp05.observation import fit_map
from wp05.pilot import suites, criterion
from wp05.replay import View, replay, training_view
from wp06.model import Integrated, objective, quantiles
from wp06.run import ROOT
from wp06.train_real_force import load_dataset
from .guard import verify
from .inputs import Conditions, events_for
from .warning import OUT, risk300, neural_risk300, rates, threshold

CFG = ROOT / "configs/wp07-repair-training.json"
SETTINGS = json.loads(CFG.read_bytes())


def digest(values):
    return hashlib.sha256(json.dumps(sorted(values)).encode()).hexdigest()


def optimizer(modules, steps):
    groups = []
    for module, lr in modules:
        for name, p in module.named_parameters():
            if p.requires_grad:
                groups.append(
                    dict(
                        params=[p],
                        lr=lr,
                        weight_decay=0.01
                        if p.ndim >= 2 and "norm" not in name and "rate" not in name
                        else 0.0,
                    )
                )
    opt = torch.optim.AdamW(groups)
    warm = max(1, math.ceil(0.05 * steps))

    def factor(i):
        if i < warm:
            return (i + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, steps - warm)))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


def update(opt, sched, v):
    opt.zero_grad(set_to_none=True)
    v.backward()
    torch.nn.utils.clip_grad_norm_(
        [p for g in opt.param_groups for p in g["params"]], 1, error_if_nonfinite=True
    )
    opt.step()
    sched.step()
    return float(v.detach())


def run(ds, index, arch, ablation, split, s, tails, labels, events, prefix=False):
    start = time.monotonic()
    torch.manual_seed(0)
    arm, regimes = SETTINGS["arms"][arch]
    held = split["inner"][index]["validation"]
    cal = split["inner"][(index + 1) % 4]["validation"]
    rest = sorted(set(s) - set(held) - set(cal))
    monitor = [rest[0]]
    fit = rest[1:]
    fb = fallback_reference([s[u] for u in fit])
    enabled = ablation in ("both", "context")
    qual = ablation in ("both", "quality")
    cond = Conditions([s[u].context for u in fit])
    fusion = Fusion(arm)

    def get(u, view, rng=None, train=False):
        ev = events[u]
        if train:
            ev = [e for e in ev if e.time < tails[u]["endpoint_s"]]
        return replay(ev, view, rng)[0]

    def batch(units, traces):
        b = pack(traces, fb)
        if not qual:
            b["quality"].fill_(torch.nan)
        c = (
            cond([s[u].context for u in units])
            if enabled
            else torch.zeros(len(units), 16)
        )
        # Run-level settings are known before cutting begins for these releases.
        b["c_event"] = c[:, None].expand(-1, b["times"].shape[1], -1)
        b["c_interval"] = b["c_event"]
        return b

    def targets(units, traces, b):
        y = torch.full_like(b["times"], torch.nan)
        for i, tr in enumerate(traces):
            y[i, : len(tr)] = torch.tensor(
                [labels.get(p.event, float("nan")) for p in tr], dtype=y.dtype
            )
        return y

    def gap(units, traces):
        return torch.tensor(
            [tails[u]["endpoint_s"] - tr[-1].time for u, tr in zip(units, traces)],
            dtype=torch.double,
        )

    def key(tr):
        return tuple(
            (
                p.event,
                p.time,
                tuple((k, v.key) for k, v in p.readings.items()),
                p.interaction,
            )
            for p in tr
        )

    def train_batches():
        us = list(np.random.default_rng(0).permutation(fit))
        for i in range(0, len(us), 2):
            units = us[i : i + 2]
            trs = [
                get(
                    u,
                    *training_view(0, digest(split["train"]), digest(fit), 0, u),
                    train=True,
                )
                for u in units
            ]
            b = batch(units, trs)
            yield units, trs, b, targets(units, trs, b)

    fusion.fit_scales(
        {u: batch([u], [get(u, View("physical"), train=True)]) for u in fit}, fit
    )
    positive = [
        np.mean([np.log(labels[e] / 100) for e in s[u].ids if e in labels]) for u in fit
    ]
    fusion.direct[-1].bias.data[0] = np.mean(positive)
    steps = math.ceil(len(fit) / 2)
    opt, sched = optimizer([(fusion, 0.0003), (cond, 0.0003)], steps)
    curves = {"fusion": []}
    for units, tr, b, y in train_batches():
        curves["fusion"].append(
            update(opt, sched, losses(fusion(b, b["c_event"]), y.float(), b["query"]))
        )
    fusion.eval()
    cond.eval()
    monitors = {}
    core = None

    @torch.no_grad()
    def validate(phase, large=False):
        memo = {}
        metrics = {}
        details = {}
        u = monitor[0]
        for name, v in suites(large):
            tr = get(u, v, train=True)
            identity = key(tr)
            if identity not in memo:
                b = batch([u], [tr])
                y = targets([u], [tr], b)
                mask = b["query"] & y.isfinite()
                if phase == "fusion":
                    mean = distribution(fusion(b, b["c_event"])["direct"])[2]
                else:
                    o = core.forward_sequence(b)
                    mean = o["mean"]
                value = (
                    float((mean[mask] - y[mask]).abs().mean())
                    if phase != "hmm"
                    else float(objective(o, y, b["query"], gap([u], [tr]), "hmm")[1])
                )
                memo[identity] = value
            metrics[name] = memo[identity]
            details[name] = dict(
                score=memo[identity],
                realized=["".join(p.readings) for p in tr],
                unreached=v.mode == "fixed_block" and max(p.op for p in tr) < v.onset,
            )
        return dict(J=float(criterion(metrics)), views=details)

    monitors["fusion"] = validate("fusion")
    with torch.no_grad():
        groups = {}
        for u in fit:
            memo = {}
            groups[u] = {}
            for name, v in suites():
                tr = get(u, v, train=True)
                identity = key(tr)
                if identity not in memo:
                    b = batch([u], [tr])
                    o = fusion(b, b["c_event"])
                    memo[identity] = o["h"][o["active"]]
                groups[u][name] = memo[identity]
        basis = fit_map(groups, fit)
    cond.requires_grad_(False)
    life = float(np.mean([tails[u]["endpoint_s"] for u in fit]))
    core = Integrated(
        life, fb, arm=arm, regimes=regimes, source_components=(fusion, basis)
    )
    assert core.hmm.config.states == 4 * regimes
    for head in core.heads:
        head.bias.data[0] = np.mean(positive)
    trace = []
    for phase in ("hmm", "expert", "joint"):
        core.zero_grad(set_to_none=True)
        core.hmm.requires_grad_(phase != "expert")
        core.trunk.requires_grad_(phase != "hmm")
        core.heads.requires_grad_(phase != "hmm")
        opt, sched = optimizer(
            [(core.hmm, 0.0001), (core.trunk, 0.0003), (core.heads, 0.0003)], steps
        )
        core.train()
        curves[phase] = []
        for units, trs, b, y in train_batches():
            o = core.forward_sequence(b)
            v, _ = objective(o, y, b["query"], gap(units, trs), phase)
            if prefix and phase in ("hmm", "joint"):
                from wp03.core import lse, tail_factor

                eligible = (
                    b["query"]
                    & y.isfinite()
                    & torch.cat(
                        (b["valid"][:, 1:], torch.zeros_like(b["valid"][:, :1])), 1
                    )
                )
                uidx, j = eligible.nonzero(as_tuple=True)
                if len(j):
                    factors = tail_factor(o["q"][uidx, j], "exact", gap_s=y[uidx, j])
                    term = -lse(o["filtered"].log_gamma[uidx, j] + factors, -1)
                    count = eligible.sum(1)
                    v = v + (term / count[uidx]).sum() / (count > 0).sum()
            curves[phase].append(update(opt, sched, v))
            if phase == "joint":
                trace.append(
                    dict(
                        units=list(units),
                        requested=[[p.requested for p in t] for t in trs],
                        ancestry=[[p.ancestry for p in t] for t in trs],
                    )
                )
        core.eval()
        monitors[phase] = validate(phase, phase == "joint")

    @torch.no_grad()
    def forecast(u):
        tr = get(u, View("physical"))
        b = batch([u], [tr])
        o = core.forward_sequence(b)
        i = [j for j, p in enumerate(tr) if p.event in labels]
        bounds = quantiles(o["filtered"].log_gamma[0, i], o["mu"][0, i], o["sd"][0, i])
        return dict(
            events=[tr[j].event for j in i],
            y=[labels[tr[j].event] for j in i],
            mean=o["mean"][0, i].tolist(),
            passage=o["passage_mean"][0, i].tolist(),
            lo=bounds[:, 0].tolist(),
            hi=bounds[:, 2].tolist(),
            ctmc=risk300(o)[0, i].tolist(),
            neural=neural_risk300(o)[0, i].tolist(),
        )

    calibration = {u: forecast(u) for u in cal}
    ts = {
        k: threshold([dict(y=r["y"], risk=r[k]) for r in calibration.values()])
        for k in ("ctmc", "neural")
    }
    predictions = {u: forecast(u) for u in held}
    alarms = {
        k: {u: rates(r["y"], r[k], ts[k]) for u, r in predictions.items()} for k in ts
    }
    tag = f"{arch}-{ablation}" + ("-prefix" if prefix else "")
    folder = OUT / "verified-fits" / ds / tag
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{index}.pt"
    torch.save(
        dict(
            weights=core.state_dict(),
            condition=cond.state_dict(),
            basis=basis,
            fb=torch.tensor(fb),
            life=life,
            architecture=arch,
            ablation=ablation,
            fit=fit,
            monitor=monitor,
            calibration=cal,
            query=held,
            thresholds=ts,
            execution_lock=verify(),
            protocol=sha(CFG),
            prefix_protocol=sha(ROOT / "configs/wp07-repair-prefix.json")
            if prefix
            else None,
            input_hashes={u: sha(OUT / "features" / f"{ds}-{u}.npz") for u in s},
        ),
        path,
    )
    path.with_suffix(".sha256").write_text(sha(path), encoding="ascii")
    write_json(
        path.with_suffix(".json"),
        dict(
            checkpoint=sha(path),
            architecture=arch,
            ablation=ablation,
            fit=fit,
            monitor=monitor,
            calibration=cal,
            query=held,
            thresholds=ts,
            predictions=predictions,
            calibration_predictions=calibration,
            alarms=alarms,
            monitors=monitors,
            curves=curves,
            training_trace=trace,
            wall_s=time.monotonic() - start,
        ),
    )
    print(ds, index, arch, ablation, round(time.monotonic() - start, 1), flush=True)


def check_saved(dest, ds, arch, ablation, prefix, series):
    path = dest.with_suffix(".pt")
    if json.loads(dest.read_bytes())["checkpoint"] != sha(path):
        raise ValueError("Checkpoint fingerprint mismatch")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if (
        ck.get("execution_lock") != verify()
        or ck["protocol"] != sha(CFG)
        or ck["architecture"] != arch
        or ck["ablation"] != ablation
        or ck.get("prefix_protocol")
        != (sha(ROOT / "configs/wp07-repair-prefix.json") if prefix else None)
    ):
        raise ValueError("Checkpoint protocol mismatch")
    expected = {u: sha(OUT / "features" / f"{ds}-{u}.npz") for u in series}
    if ck["input_hashes"] != expected:
        raise ValueError("Changed measured input artifact")


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("dataset", choices=("nonastreda", "matwi"))
    arg.add_argument("--prefix-only", action="store_true")
    arg.add_argument("--fold", type=int, choices=range(4))
    args = arg.parse_args()
    verify()
    ds = args.dataset
    torch.set_num_threads(2)
    split, s, tails, labels = load_dataset(ds)
    events = events_for(ds, s)
    for i in (range(4) if args.fold is None else [args.fold]):
        for arch, ablation in (
            [("A2", "both")] if args.prefix_only else SETTINGS["comparisons"]
        ):
            tag = f"{arch}-{ablation}" + ("-prefix" if args.prefix_only else "")
            dest = OUT / "verified-fits" / ds / tag / f"{i}.json"
            if dest.exists():
                check_saved(dest, ds, arch, ablation, args.prefix_only, s)
                continue
            run(
                ds, i, arch, ablation, split, s, tails, labels, events, args.prefix_only
            )


if __name__ == "__main__":
    main()
