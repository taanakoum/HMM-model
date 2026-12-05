"""Real force-only CPU pilot with matched grouped evaluation and causal lag covariates."""

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from wp01.acquire import sha, write_json
from wp02.data import CLOCK, Release, load_series
from wp02.features import fallback_reference
from wp05.batch import pack
from wp05.fusion import Fusion, losses
from wp05.observation import fit_map
from wp05.replay import View, replay
from wp06.model import Integrated, objective, quantiles
from wp06.real_development import CACHE, force_events
from wp06.run import ROOT

CONFIG = ROOT / "configs/real-force-training.json"
CFG = json.loads(CONFIG.read_bytes())
OUT = ROOT / "artifacts/real-force-training"
RMS = [1, 17, 33]


def packets(series):
    return replay(force_events(series), View("physical", "permanent", "F"))[0]


def lag_features(batch, scale):
    """Carry the previous available force packet, updating only after query emission."""
    x = batch["physical"][0, :, RMS].double()
    known = x.isfinite() & scale.known[RMS]
    norm = (x - scale.mean[RMS]) / scale.sd[RMS]
    times = batch["times"][0]
    active = known.any(1)
    indices = torch.arange(len(times))
    latest = torch.where(active, indices, -1).cummax(0).values
    previous = torch.cat((latest.new_tensor([-1]), latest[:-1]))
    ix = previous.clamp_min(0)
    mask = known[ix] & (previous >= 0)[:, None]
    age = torch.where(previous >= 0, (times - times[ix]).clamp_min(0), 0)
    return torch.cat(
        (torch.where(mask, norm[ix], 0), mask, torch.log1p(age[:, None] / 100)), 1
    )[None]


class RealForce(nn.Module):
    def __init__(self, fusion, basis, fb, life, log_location):
        super().__init__()
        self.core = Integrated(life, fb, arm="F0", source_components=(fusion, basis))
        self.lag = nn.Linear(7, 123, bias=False).double()
        nn.init.zeros_(self.lag.weight)
        with torch.no_grad():
            for head in self.core.heads:
                head.bias[0] = log_location

    def prepare(self, b):
        return self.core.encode(b), lag_features(
            b, self.core.fusion.adapters.scales["physical"]
        )

    def forward(self, prepared, use_lag):
        enc, lag = prepared
        *other, history = enc
        return self.core.predict(
            (
                *other,
                history.double() + self.lag(lag if use_lag else torch.zeros_like(lag)),
            )
        )


def step(opt, model, loss):
    if not torch.isfinite(loss):
        raise ArithmeticError("Nonfinite loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    opt.step()


def load_dataset(ds):
    rel = Release()
    fold = rel.read(ds + "/folds.json")[0]
    units = fold["train"]
    path = CACHE / ds
    manifest = json.loads((path / "manifest.json").read_bytes())
    assert set(units) == set(manifest["observed_tools"]) and set(units).isdisjoint(
        fold["test"]
    )
    for u in units:
        assert sha(path / (u + ".npz")) == manifest["sha256"][u]
    series = load_series(path, units)
    raw = rel.read(f"{ds}/{CLOCK[ds]}/targets.json")
    tails = {r["tool"]: r for r in raw["tails"] if r["tool"] in units}
    assert all(r["endpoint_kind"] == "exact" for r in tails.values())
    ids = {str(e) for s in series.values() for e in s.ids}
    labels = {
        r["event_id"]: r["rul_s"]
        for r in raw["landmarks"]
        if r["event_id"] in ids and r["rul_valid"]
    }
    return fold, series, tails, labels


def changed(before, now):
    return float((now.detach() - before).abs().max())


def run_fold(
    ds,
    idx,
    rot,
    series,
    tails,
    labels,
    deadline,
    *,
    sequences=None,
    model_class=RealForce,
    destination=OUT,
    protocol=CONFIG,
    scenarios=None,
    seed=CFG["seed"],
    arms=("no_lag", "lag"),
):
    def budget():
        if time.monotonic() > deadline:
            raise TimeoutError("Real CPU pilot cap exceeded")

    fit, query = rot["train"], rot["validation"]
    assert set(fit).isdisjoint(query)
    torch.manual_seed(seed)
    fb = fallback_reference([series[u] for u in fit])
    ps = {
        u: packets(series[u]) if sequences is None else sequences[u]
        for u in fit + query
    }
    # Endpoint declarations are supervision. Only fitting sequences stop before closure.
    for u in fit:
        ps[u] = [p for p in ps[u] if p.time < tails[u]["endpoint_s"]]
    bs = {u: pack([p], fb) for u, p in ps.items()}

    def target(u):
        return torch.tensor(
            [[labels.get(p.event, float("nan")) for p in ps[u]]], dtype=torch.double
        )

    ys = {u: target(u) for u in fit}
    location = float(
        np.mean([float((ys[u][ys[u].isfinite()] / 100).log().mean()) for u in fit])
    )
    fusion = Fusion("F0")
    fusion.fit_scales({u: bs[u] for u in fit}, fit)
    fusion.direct[-1].bias.data[0] = location
    opt = torch.optim.AdamW(fusion.parameters(), lr=CFG["learning_rate"])
    start_pools = [p.in_proj_weight.detach().clone() for p in fusion.pool]
    for _ in range(CFG["fusion_epochs"]):
        for u in fit:
            budget()
            step(opt, fusion, losses(fusion(bs[u]), ys[u].float(), bs[u]["query"]))
    fusion.eval()
    with torch.no_grad():
        groups = {}
        for u in fit:
            f = fusion(bs[u])
            condition = "force" if sequences is None else "natural_multimodal"
            groups[u] = {condition: f["h"][f["active"]]}
        basis = fit_map(groups, fit)
    life = np.mean([tails[u]["endpoint_s"] for u in fit])
    base = model_class(fusion, basis, fb, float(life), location)
    inputs = {u: base.prepare(bs[u]) for u in fit + query}
    scale = fusion.adapters.scales["physical"]

    def profile(us):
        tail_rates = []
        known_rates = []
        for u in us:
            x = bs[u]["physical"]
            known = x.isfinite() & scale.known
            z = (x - scale.mean) / scale.sd
            tail_rates.append(float((z[known].abs() > 3).double().mean()))
            known_rates.append(float(known.double().mean()))
        return dict(
            observed_fraction=np.mean(known_rates), beyond_3sd=np.mean(tail_rates)
        )

    bundle = dict(
        fit=fit,
        query=query,
        life=float(life),
        location=location,
        fb=torch.tensor(fb),
        basis=basis,
    )
    output = {}
    for arm in arms:
        torch.manual_seed(seed)
        m = copy.deepcopy(base)
        opt = torch.optim.AdamW(
            [p for p in m.parameters() if p.requires_grad], lr=CFG["learning_rate"]
        )
        watched = dict(
            emission=m.core.hmm.emission[-1].weight,
            rate=m.core.hmm.degradation_rate[-1].weight,
            expert=m.core.heads[0].weight,
            lag=m.lag.weight,
        )
        before = {k: p.detach().clone() for k, p in watched.items()}
        curve = []
        for _ in range(CFG["joint_epochs"]):
            m.train()
            epoch = []
            for u in fit:
                budget()
                out = m(inputs[u], arm == "lag")
                gap = tails[u]["endpoint_s"] - ps[u][-1].time
                loss, _ = objective(
                    out, ys[u], bs[u]["query"], torch.tensor([gap]), "joint"
                )
                step(opt, m, loss)
                epoch.append(float(loss.detach()))
            curve.append(float(np.mean(epoch)))
        updates = {k: changed(before[k], v) for k, v in watched.items()}
        updates["fusion_pool"] = changed(start_pools[0], fusion.pool[0].in_proj_weight)
        assert all(
            updates[k] > 0 for k in ("emission", "rate", "expert", "fusion_pool")
        ) and (updates["lag"] > 0) == (arm == "lag")
        m.eval()
        predictions = {}
        with torch.no_grad():
            for u in query:
                budget()
                # Forecast first; held-out labels only enter evaluation below.
                out = m(inputs[u], arm == "lag")
                bounds = quantiles(out["filtered"].log_gamma, out["mu"], out["sd"])
                target_y = target(u)[0]
                keep = target_y.isfinite()
                predictions[u] = dict(
                    events=[p.event for p, k in zip(ps[u], keep) if k],
                    observed_s=target_y[keep].tolist(),
                    mean_s=out["mean"][0, keep].tolist(),
                    passage_s=out["passage_mean"][0, keep].tolist(),
                    lower_s=bounds[0, keep, 0].tolist(),
                    upper_s=bounds[0, keep, 2].tolist(),
                )
        shifts = [
            changed(start, module.in_proj_weight)
            for start, module in zip(start_pools, fusion.pool, strict=True)
        ]
        diagnostics = {}
        if arm == "lag" and scenarios:
            with torch.no_grad():
                for scenario, traces in scenarios.items():
                    diagnostics[scenario] = {}
                    for u in query:
                        budget()
                        timeline = traces[u]
                        pred = m(m.prepare(pack([timeline], fb)), True)["mean"][0]
                        diagnostics[scenario][u] = {
                            p.event: float(value)
                            for p, value in zip(timeline, pred, strict=True)
                            if p.event in labels
                        }
        file = destination / f"{ds}-{idx}-{arm}.pt"
        torch.save(
            dict(
                **bundle,
                weights=m.state_dict(),
                arm=arm,
                dataset=ds,
                protocol_sha256=sha(protocol),
            ),
            file,
        )
        output[arm] = dict(
            curve=curve,
            updates=updates,
            pooling_weight_changes=shifts,
            scenarios=diagnostics,
            predictions=predictions,
            checkpoint=file.name,
            sha256=sha(file),
        )
    return dict(
        fit=fit,
        query=query,
        source_profile=profile(fit),
        query_profile=profile(query),
        rank16=float(basis["eigenvalues"][-1]),
        rank_tol=basis["tolerance"],
        arms=output,
    )


def load_checkpoint(path):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if ck["protocol_sha256"] != sha(CONFIG):
        raise ValueError("Checkpoint protocol mismatch")
    model = RealForce(
        Fusion("F0"), ck["basis"], ck["fb"].numpy(), ck["life"], ck["location"]
    )
    model.load_state_dict(ck["weights"])
    return model.eval(), ck


def main():
    start = time.monotonic()
    deadline = start + CFG["wall_cap_s"]
    torch.set_num_threads(CFG["threads"])
    OUT.mkdir(exist_ok=True, parents=True)
    result = {}
    for ds in CLOCK:
        fold, s, t, l = load_dataset(ds)
        result[ds] = []
        for i, rot in enumerate(fold["inner"]):
            result[ds].append(run_fold(ds, i, rot, s, t, l, deadline))
            print(ds, i, flush=True)
    if time.monotonic() > deadline:
        raise TimeoutError("Real CPU pilot cap exceeded")
    write_json(
        OUT / "result.json",
        dict(
            protocol_sha256=sha(CONFIG),
            folds=result,
            wall_s=time.monotonic() - start,
            device="cpu",
            support=[],
            outer_unlock=False,
        ),
    )
    summarize(result)


def summarize(result, destination=OUT):
    summary = {}
    for ds, folds in result.items():
        table = {}
        for f in folds:
            for a, arm in f["arms"].items():
                for u, p in arm["predictions"].items():
                    y, m, fp, lo, hi = (
                        np.array(p[k])
                        for k in (
                            "observed_s",
                            "mean_s",
                            "passage_s",
                            "lower_s",
                            "upper_s",
                        )
                    )
                    if (
                        not np.isfinite([y, m, fp, lo, hi]).all()
                        or not (hi >= lo).all()
                    ):
                        raise ValueError("Invalid held-out forecast")
                    table.setdefault(u, {})[a] = dict(
                        mae_s=float(abs(y - m).mean()),
                        bias_s=float((m - y).mean()),
                        passage_mae_s=float(abs(fp - y).mean()),
                        coverage90=float(((lo <= y) & (y <= hi)).mean()),
                        width_s=float((hi - lo).mean()),
                        n=len(y),
                    )
        agg = {
            a: {
                k: float(np.mean([v[a][k] for v in table.values()]))
                for k in ("mae_s", "bias_s", "passage_mae_s", "coverage90", "width_s")
            }
            for a in ("no_lag", "lag")
        }
        d = np.array([v["lag"]["mae_s"] - v["no_lag"]["mae_s"] for v in table.values()])
        interval = np.quantile(
            np.random.default_rng(607).choice(d, (2000, len(d))).mean(1), [0.025, 0.975]
        )
        summary[ds] = dict(
            summary=agg,
            per_tool=table,
            paired_lag_delta_s=d.mean(),
            bootstrap95_s=interval.tolist(),
        )
    write_json(destination / "metrics.json", summary)
    return summary


if __name__ == "__main__":
    main()
