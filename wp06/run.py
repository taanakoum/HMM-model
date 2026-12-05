"""CPU integration pilot. Targets enter the loss only after causal inference."""

import copy
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from wp01.acquire import write_json, sha
from wp05.pilot import cohort, source_reference, suites, criterion
from wp05.replay import View, replay, training_view
from wp05.batch import pack
from .model import Integrated, objective, quantiles

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/wp06.json").read_bytes())
OUT = ROOT / "artifacts/wp06"


def bundle(model, series, ends, units, views):
    packets = [replay(series[u], *v)[0] for u, v in zip(units, views, strict=True)]
    b = pack(packets, model.fallback)
    y = torch.tensor([ends[u] for u in units], dtype=torch.double)[:, None] - b["times"]
    return (
        model.encode(b),
        y,
        b["query"],
        y[torch.arange(len(units)), b["valid"].sum(1) - 1],
    )


def main(output=OUT, resume=None):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    start = time.monotonic()
    cpu = time.process_time()
    output = Path(output)
    saved_run = (
        torch.load(resume, weights_only=True, map_location="cpu") if resume else None
    )
    identity = dict(
        config=sha(ROOT / "configs/wp06.json"),
        map=sha(ROOT / "artifacts/wp05/F1-observation.pt"),
        fusion=sha(ROOT / "artifacts/wp05/F1.pt"),
    )
    if saved_run and saved_run["identity"] != identity:
        raise ValueError("Incompatible checkpoint configuration or upstream artifacts")
    output.mkdir(parents=True, exist_ok=True)
    train, ends = cohort(0, 32)
    val, ve = cohort(1, 8)
    model = Integrated(np.mean(list(ends.values())), source_reference(train))
    validation = {k: bundle(model, val, ve, list(val), [(v,)] * 8) for k, v in suites()}
    history = copy.deepcopy(saved_run["history"]) if saved_run else {}
    resume_checks = copy.deepcopy(saved_run["resume_checks"]) if saved_run else {}

    def checktime():
        if time.monotonic() - start > CFG["wall_budget_s"]:
            raise TimeoutError("WP06 CPU budget exhausted")

    for phase, epochs in CFG["phase_epochs"].items():
        if phase in history:
            continue
        model.zero_grad(set_to_none=True)
        model.hmm.requires_grad_(phase != "expert")
        model.trunk.requires_grad_(phase != "hmm")
        model.heads.requires_grad_(phase != "hmm")
        groups = []
        for module, lr in [
            (model.hmm, 0.0001),
            (model.trunk, 0.0003),
            (model.heads, 0.0003),
        ]:
            for name, p in module.named_parameters():
                if p.requires_grad:
                    groups.append(
                        dict(
                            params=[p],
                            lr=lr,
                            weight_decay=0.01
                            if p.ndim > 1 and "rate" not in name
                            else 0.0,
                        )
                    )
        opt = torch.optim.AdamW(groups)
        total = epochs * 16
        warm = math.ceil(total * 0.05)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda t: (
                min((t + 1) / warm, 1.0)
                if t < warm
                else 0.5 * (1 + math.cos(math.pi * (t - warm) / (total - warm)))
            ),
        )
        best = math.inf
        curve = []
        training = []

        def update(data):
            enc, y, query, gap = data
            opt.zero_grad()
            v, _ = objective(model.predict(enc), y, query, gap, phase)
            v.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]],
                1.0,
                error_if_nonfinite=True,
            )
            opt.step()
            sched.step()
            return float(v.detach())

        if saved_run:
            if saved_run["phase"] != phase or saved_run["epoch"] != 0:
                raise ValueError("Unexpected phase boundary in resume artifact")
            model.load_state_dict(saved_run["model"])
            opt.load_state_dict(saved_run["opt"])
            sched.load_state_dict(saved_run["scheduler"])
            torch.set_rng_state(saved_run["rng"])
        for epoch in range(epochs):
            checktime()
            model.train()
            losses = []
            order = list(np.random.default_rng([606, epoch]).permutation(list(train)))
            begin = 0
            if saved_run:
                if list(order) != saved_run["order"]:
                    raise ValueError("Incompatible training order")
                begin = saved_run["offset"]
                losses = list(saved_run["losses"])
                saved_run = None
            for offset in range(begin, 32, 2):
                us = order[offset : offset + 2]
                data = bundle(
                    model,
                    train,
                    ends,
                    us,
                    [
                        training_view(0, "wp06train", "wp06val", epoch, str(u))
                        for u in us
                    ],
                )
                if epoch == 0 and offset == 2:
                    path = output / (phase + "-resume.pt")
                    torch.save(
                        dict(
                            model=model.state_dict(),
                            opt=opt.state_dict(),
                            scheduler=sched.state_dict(),
                            rng=torch.get_rng_state(),
                            epoch=epoch,
                            offset=offset,
                            order=list(map(str, order)),
                            phase=phase,
                            identity=identity,
                            history=history,
                            resume_checks=resume_checks,
                            losses=losses,
                        ),
                        path,
                    )
                    ref = update(data)
                    expected = copy.deepcopy(model.state_dict())
                    saved = torch.load(path, weights_only=True)
                    model.load_state_dict(saved["model"])
                    opt.load_state_dict(saved["opt"])
                    sched.load_state_dict(saved["scheduler"])
                    torch.set_rng_state(saved["rng"])
                    repeat = update(data)
                    assert ref == repeat and all(
                        torch.equal(t, model.state_dict()[k])
                        for k, t in expected.items()
                        if torch.is_tensor(t)
                    )
                    resume_checks[phase] = True
                    losses.append(repeat)
                else:
                    losses.append(update(data))
            model.eval()
            scores = {}
            with torch.no_grad():
                for k, (enc, y, query, gap) in validation.items():
                    o = model.predict(enc)
                    scores[k] = (
                        float(objective(o, y, query, gap, phase)[1])
                        if phase == "hmm"
                        else float(
                            (
                                torch.where(query, (o["mean"] - y).abs(), 0.0).sum(1)
                                / query.sum(1)
                            ).mean()
                        )
                    )
            monitor = float(criterion(scores))
            curve.append(monitor)
            training.append(float(np.mean(losses)))
            if monitor < best:
                best = monitor
                weights = copy.deepcopy(model.state_dict())
        model.load_state_dict(weights)
        history[phase] = dict(
            selected_epoch=int(np.argmin(curve)) + 1,
            validation=curve,
            training=training,
        )
        print(phase, history[phase]["selected_epoch"], flush=True)
    torch.save(model.state_dict(), output / "selected.pt")
    write_json(
        output / "freeze.json",
        dict(
            history=history,
            weights=sha(output / "selected.pt"),
            config=sha(ROOT / "configs/wp06.json"),
        ),
    )
    test, te = cohort(2, 12)
    model.eval()
    rows = []
    with torch.no_grad():
        for k, v in suites():
            enc, y, q, gap = bundle(model, test, te, list(test), [(v,)] * 12)
            o = model.predict(enc)
            bounds = quantiles(o["filtered"].log_gamma, o["mu"], o["sd"])
            for i, u in enumerate(test):
                for head in ("mean", "passage_mean"):
                    rows.append(
                        dict(
                            tool=u,
                            scenario=k,
                            head=head,
                            mae_s=float((o[head][i, q[i]] - y[i, q[i]]).abs().mean()),
                        )
                    )
    checks = {}
    for policy, subset in (("feed", "FIT"), ("feed", "F"), ("physical", "T")):
        u = next(iter(test))
        p = replay(test[u], View(policy, "permanent", subset))[0]
        with torch.no_grad():
            batch = model.forward_sequence(pack([p], model.fallback))
        st = model.start_tool(u)
        err = 0.0
        for j, event in enumerate(p):
            st, pred = model.step(st, u, event)
            for field in ("mean", "passage_mean", "gamma", "mu", "sd"):
                torch.testing.assert_close(
                    pred[field], batch[field][0, j], atol=1e-3, rtol=1e-5
                )
                err = max(err, float((pred[field] - batch[field][0, j]).abs().max()))
        checks[policy + subset] = err
    checktime()
    passed = all(min(v["training"][1:]) < v["training"][0] for v in history.values())
    write_json(
        output / "result.json",
        dict(
            history=history,
            resume_checks=resume_checks,
            parity=checks,
            rows=rows,
            gate=passed,
            wall_s=time.monotonic() - start,
            cpu_s=time.process_time() - cpu,
            gpu_s=0,
        ),
    )
    if not passed:
        raise SystemExit("Registered training objective gate failed")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume and args.output.resolve() == args.resume.resolve().parent:
        parser.error("choose a separate output directory to preserve the original run")
    main(args.output, args.resume)
