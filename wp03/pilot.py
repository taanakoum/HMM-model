"""Bounded factorial CTMC learning controls, entirely synthetic and CPU-only."""

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import gammaincc
from scipy.stats import gamma as gamma_dist

from wp01.acquire import sha, write_json
from .core import TIME_SCALE, endpoint_likelihood, lse, tail_factor
from .model import CoreConfig, FactorialHMM, Packet

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs/wp03.json"
CFG = json.loads(CFG_PATH.read_bytes())


def simulate(rng, count, signal):
    """Exact competing-exponential jumps. Observations follow an independent fixed schedule."""
    series = []
    for _ in range(count):
        d = 0
        o = int(rng.integers(2))
        now = 0.0
        jumps = [(0.0, d, o)]
        while d < 2:
            lam = (0.40, 2.4)[o]
            now += rng.exponential(1 / (lam + 0.08))
            if rng.random() < lam / (lam + 0.08):
                d += 1
            else:
                o = 1 - o
            jumps.append((now, d, o))
        times = np.arange(0.0, now, 0.6)
        state = np.searchsorted([j[0] for j in jumps], times, side="right") - 1
        means = np.array([j[1:] for j in jumps])[state] * 2.0 - 1.0
        z = (
            means + rng.normal(0, 0.4, means.shape)
            if signal
            else rng.normal(0, 1, means.shape)
        )
        series.append((times * TIME_SCALE, z, now * TIME_SCALE))
    max_n = max(len(t) for t, _, _ in series)
    shape = (count, max_n)
    z = torch.zeros((*shape, 2), dtype=torch.double)
    tau = torch.zeros(shape, dtype=torch.double)
    valid = torch.zeros(shape, dtype=torch.bool)
    for i, (t, x, _) in enumerate(series):
        z[i, : len(t)] = torch.from_numpy(x)
        tau[i, : len(t)] = torch.from_numpy(t)
        valid[i, : len(t)] = True
    dt = tau - torch.cat((tau[:, :1] * 0, tau[:, :-1]), 1)
    life = torch.tensor([v[2] for v in series], dtype=torch.double)
    return z, tau, dt, valid, life


def packets(z, valid):
    shape = valid.shape
    scalar = z.new_zeros((*shape, 1))
    three = z.new_zeros((*shape, 3))
    fresh = torch.zeros_like(three, dtype=torch.bool)
    fresh[:, :, 0] = valid
    quality = z.new_zeros((*shape, 3, 5))
    return Packet(
        scalar,
        scalar,
        scalar,
        quality,
        quality.bool(),
        three,
        fresh,
        fresh,
        fresh,
        valid.double(),
    )


def initialize(config, mean_life):
    """Synthetic coordinate convention anchors state labels while leaving rates uninformative."""
    model = FactorialHMM(config, mean_life)
    with torch.no_grad():
        model.d_embed.weight[:, 0] = torch.tensor([-1.0, 1.0])
        model.o_embed.weight[:, 0] = torch.tensor([-1.0, 1.0])
        first, last = model.emission[0], model.emission[-1]
        first.weight[:4].zero_()
        first.bias[:4].zero_()
        for j, col in enumerate([0, config.state_width]):
            first.weight[2 * j, col] = 1
            first.weight[2 * j + 1, col] = -1
        last.weight.zero_()
        last.bias.zero_()
        for j in range(2):
            last.weight[j, 2 * j] = 0.65
            last.weight[j, 2 * j + 1] = -0.65
        last.bias[2:] = math.log(0.95 / (9.95 - 0.95))
    return model


def objective(model, batch):
    z, t, dt, valid, life = batch
    packet = packets(z, valid)
    out, _, _, reg = model(z, packet, packet.conditions, dt, valid)
    tail_q = model.generator(z.new_zeros((len(z), 1)))
    gaps = life - t.amax(1)
    tail = lse(out.final + tail_factor(tail_q, "exact", gap_s=gaps), -1)
    weighted = -(out.log_likelihood / valid.sum(1) + tail).mean()
    return weighted + 1e-4 * reg, weighted, out, tail_q


def scores(model, batch, usage):
    with torch.no_grad():
        _, objective_value, out, q = objective(model, batch)
        _, tau, _, valid, life = batch
        joint = out.log_gamma.exp()
        tmat = q[:, :-1, :-1]
        stage_mean = TIME_SCALE * torch.linalg.solve(
            -tmat, torch.ones_like(joint[:, 0, :])
        )
        mean = (joint * stage_mean[:, None, :]).sum(-1)
        y = life[:, None] - tau
        factors = tail_factor(
            q[:, None].expand(-1, tau.shape[1], -1, -1)[valid], "exact", gap_s=y[valid]
        )
        nll = torch.zeros_like(tau)
        nll[valid] = -lse(out.log_gamma[valid] + factors, -1)
        a, scale = usage
        age = tau.numpy()
        logsurv = gamma_dist.logsf(age, a, scale=scale)
        # E[F | F > t] - t for the fitted source gamma lifetime distribution.
        m = a * scale * gammaincc(a + 1, age / scale) / gammaincc(a, age / scale) - age
        base_nll = -gamma_dist.logpdf(life[:, None].numpy(), a, scale=scale) + logsurv

        def tool_means(values):
            return (
                torch.where(valid, torch.as_tensor(values), 0.0).sum(1) / valid.sum(1)
            ).tolist()

        result = dict(
            objective=float(objective_value),
            per_tool_mae_s=tool_means(abs(mean - y)),
            per_tool_usage_mae_s=tool_means(abs(m - y.numpy())),
            per_tool_landmark_nll_s=tool_means(nll),
            per_tool_usage_landmark_nll_s=tool_means(base_nll),
            exact_mean_sequence_nll_s=float(
                -endpoint_likelihood(out, q, "exact", gap_s=life - tau.amax(1)).mean()
            ),
        )
        for name in list(result):
            if name.startswith("per_tool"):
                result[name.removeprefix("per_tool_")] = float(np.mean(result[name]))
        return result


def fit(seed, scenario, deadline):
    torch.manual_seed(seed)
    batches = [
        simulate(
            np.random.default_rng(
                np.random.SeedSequence([seed, i, int(scenario == "noise")])
            ),
            CFG[key],
            scenario == "informative",
        )
        for i, key in enumerate(("train_tools", "validation_tools", "test_tools"))
    ]
    train, val, test = batches
    config = CoreConfig(**CFG["toy"])
    model = initialize(config, float(train[-1].mean()))
    usage_shape, _, usage_scale = gamma_dist.fit(train[-1].numpy(), floc=0)
    usage = (usage_shape, usage_scale)
    initial = copy.deepcopy(model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=CFG["learning_rate"])
    best_loss = math.inf
    best = None
    best_epoch = 0
    for epoch in range(1, CFG["epochs"] + 1):
        if time.monotonic() > deadline:
            raise TimeoutError("WP03 CPU budget exhausted")
        opt.zero_grad()
        loss, *_ = objective(model, train)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite HMM objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if epoch % CFG["validation_every"] == 0:
            with torch.no_grad():
                monitor = float(objective(model, val)[1])
            if monitor < best_loss:
                best_loss = monitor
                best_epoch = epoch
                best = copy.deepcopy(model.state_dict())
            if (
                epoch - best_epoch
                >= CFG["patience_evaluations"] * CFG["validation_every"]
            ):
                break
    model.load_state_dict(initial)
    before = scores(model, test, usage)
    model.load_state_dict(best)
    after = scores(model, test, usage)
    checkpoint = ROOT / "artifacts/wp03/checkpoints" / f"{scenario}-{seed}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    return dict(
        seed=seed,
        scenario=scenario,
        best_epoch=best_epoch,
        checkpoint=checkpoint.relative_to(ROOT).as_posix(),
        checkpoint_sha256=sha(checkpoint),
        epochs=epoch,
        validation_monitor=best_loss,
        initial=before,
        trained=after,
        source_usage_gamma_shape=usage_shape,
        source_usage_gamma_scale_s=usage_scale,
        fitted_q_per_100_s=model.generator(torch.zeros(1, dtype=torch.double))
        .detach()
        .tolist(),
    )


def main():
    torch.set_num_threads(CFG["threads"])
    start = time.monotonic()
    cpu = time.process_time()
    rows = []
    for scenario in CFG["scenarios"]:
        for seed in CFG["seeds"]:
            rows.append(fit(seed, scenario, start + CFG["wall_budget_s"]))
            print(scenario, seed, "complete", flush=True)
    informative = [r for r in rows if r["scenario"] == "informative"]

    def gain(key, field, reference):
        return float(
            np.mean([r["trained"][key] - r[field][reference] for r in informative])
        )

    deltas = dict(
        objective=gain("objective", "initial", "objective"),
        mae_s=gain("mae_s", "trained", "usage_mae_s"),
        landmark_nll=gain("landmark_nll_s", "trained", "usage_landmark_nll_s"),
    )
    passed = all(v < 0 for v in deltas.values())
    result = dict(
        version=CFG["version"],
        fit_scope="synthetic source tools only",
        support_scope=[],
        query_scope="independent synthetic test cohorts",
        evidence="SYNTHETIC_NUMERICAL_PILOT_ONLY",
        config_sha256=sha(CFG_PATH),
        code={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
        positive_deltas=deltas,
        positive_gate_passed=passed,
        rows=rows,
        wall_s=time.monotonic() - start,
        cpu_s=time.process_time() - cpu,
        gpu_s=0,
    )
    write_json(ROOT / "artifacts/wp03/synthetic-pilot.json", result)
    print(deltas, flush=True)
    if not passed:
        raise SystemExit("Registered positive synthetic gate failed")


if __name__ == "__main__":
    main()
