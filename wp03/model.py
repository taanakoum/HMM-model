"""Factorial rates and conditional Gaussian emissions for a fixed observation map."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .core import TIME_SCALE, filter_sequence


@dataclass(frozen=True)
class CoreConfig:
    degradation_states: int = 5
    regimes: int = 3
    conditions: int = 16
    observations: int = 16
    history: int = 32
    status: int = 64
    state_width: int = 16
    hidden: int = 64

    def __post_init__(self):
        if (
            self.degradation_states < 2
            or min(self.regimes, self.observations, self.state_width, self.hidden) < 1
            or min(self.conditions, self.history, self.status) < 0
        ):
            raise ValueError("Invalid resolved core dimensions")

    @property
    def stages(self):
        return self.degradation_states - 1

    @property
    def states(self):
        return self.stages * self.regimes

    @property
    def emission_input(self):
        return (
            2 * self.state_width
            + self.history
            + self.conditions
            + self.status
            + 15
            + 15
            + 3
            + 3
            + 3
            + 1
        )


@dataclass(frozen=True)
class Packet:
    history: torch.Tensor
    conditions: torch.Tensor
    status: torch.Tensor
    quality: torch.Tensor
    quality_known: torch.Tensor
    ages_s: torch.Tensor
    age_known: torch.Tensor
    available: torch.Tensor
    fresh: torch.Tensor
    object_count: torch.Tensor

    def context(self, idx):
        q = self.quality[idx]
        known = self.quality_known[idx]
        ages = torch.where(self.age_known[idx], self.ages_s[idx], 0.0)
        count = self.object_count[idx]
        if (ages < 0).any() or (count <= 0).any():
            raise ValueError("Invalid age or fresh packet count")
        result = torch.cat(
            [
                self.history[idx],
                self.conditions[idx],
                self.status[idx],
                torch.where(known, q, 0.0).flatten(1),
                known.flatten(1),
                torch.log1p(ages / TIME_SCALE),
                self.available[idx],
                self.fresh[idx],
                count.log1p().unsqueeze(-1),
            ],
            -1,
        ).double()
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite observed packet metadata")
        return result


class FactorialHMM(nn.Module):
    def __init__(self, config, training_mean_life_s):
        super().__init__()
        self.config = config
        # Fresh-evidence tempering (VLT spec §21.3 with a fixed reliability, RCA IT-020): every fresh log-emission is
        # multiplied by `temper` in the filter and in the HMM objective. 1.0 is the untempered registered model.
        self.temper = 1.0
        k, o, s = config.stages, config.regimes, config.states
        if not math.isfinite(training_mean_life_s) or training_mean_life_s <= 0:
            raise ValueError(
                "Rate initialization requires positive source mean lifetime"
            )
        d = torch.arange(s) // o
        r = torch.arange(s) % o
        self.register_buffer("stage", d)
        self.register_buffer("regime", r)
        self.register_buffer("advance", torch.where(d == k - 1, s, torch.arange(s) + o))
        src, dst = torch.where((d[:, None] == d[None, :]) & (r[:, None] != r[None, :]))
        self.register_buffer("op_src", src)
        self.register_buffer("op_dst", dst)
        self.d_embed = nn.Embedding(k, config.state_width)
        self.o_embed = nn.Embedding(o, config.state_width)
        width = 2 * config.state_width + config.conditions

        def rate_net(rate):
            net = nn.Sequential(
                nn.Linear(width, config.hidden), nn.GELU(), nn.Linear(config.hidden, 1)
            )
            value = rate - 1e-6
            if value <= 0:
                raise ValueError("Requested initial rate is below model floor")
            nn.init.zeros_(net[-1].weight)
            nn.init.constant_(net[-1].bias, value + math.log(-math.expm1(-value)))
            return net

        self.degradation_rate = rate_net(k * TIME_SCALE / training_mean_life_s)
        self.operating_rate = rate_net(0.05) if o > 1 else None
        self.emission = nn.Sequential(
            nn.Linear(config.emission_input, config.hidden),
            nn.GELU(),
            nn.Linear(config.hidden, 2 * config.observations),
        )
        prior = torch.full((k,), 0.03 / max(1, k - 1), dtype=torch.float64)
        prior[0] = 0.97 if k > 1 else 1
        self.initial_logits = nn.Parameter(
            (prior[:, None].expand(k, o) / o).reshape(s).log().clone()
        )
        self.double()

    def generator(self, conditions):
        cfg = self.config
        if (
            conditions.shape[-1] != cfg.conditions
            or not torch.isfinite(conditions).all()
        ):
            raise ValueError("Invalid preceding interval conditions")
        shape = conditions.shape[:-1]
        s = cfg.states
        c = conditions.double()

        def rate(net, first, second):
            emb = torch.cat((first, second), -1)
            inp = torch.cat(
                (
                    emb.expand(*shape, *emb.shape),
                    c.unsqueeze(-2).expand(*shape, len(emb), cfg.conditions),
                ),
                -1,
            )
            return F.softplus(net(inp).squeeze(-1)) + 1e-6

        d = self.d_embed(self.stage)
        o = self.o_embed(self.regime)
        lam = rate(self.degradation_rate, d, o)
        q = c.new_zeros((*shape, s + 1, s + 1))
        q[..., torch.arange(s, device=c.device), self.advance] = lam
        if self.operating_rate is not None:
            q[..., self.op_src, self.op_dst] = rate(
                self.operating_rate, o[self.op_src], o[self.op_dst]
            )
        return q - torch.diag_embed(q.sum(-1))

    def emission_parameters(self, context):
        n = len(context)
        state = torch.cat((self.d_embed(self.stage), self.o_embed(self.regime)), -1)
        pairs = torch.cat(
            (state.expand(n, -1, -1), context[:, None, :].expand(-1, len(state), -1)),
            -1,
        )
        mu, raw = self.emission(pairs).chunk(2, -1)
        return mu, 0.05 + 9.95 * torch.sigmoid(raw)

    def forward(self, z, packet, interval_conditions, dt_s, valid, prior=None):
        cfg = self.config
        if z.shape != (*valid.shape, cfg.observations) or packet.fresh.shape != (
            *valid.shape,
            3,
        ):
            raise ValueError("Packet dimensions differ from resolved core")
        if (packet.fresh[valid] & ~packet.available[valid]).any():
            raise ValueError("Fresh evidence must be available")
        q = z.new_zeros(
            (*valid.shape, cfg.states + 1, cfg.states + 1), dtype=torch.float64
        )
        if valid.any():
            q[valid] = self.generator(interval_conditions[valid])
        active = valid & packet.fresh.any(-1)
        log_b = q.new_zeros((*valid.shape, cfg.states))
        reg = q.new_zeros(())
        if active.any():
            mu, sigma = self.emission_parameters(packet.context(active))
            x = z[active].double().unsqueeze(1)
            if not torch.isfinite(x).all():
                raise ValueError("Nonfinite fresh observation")
            logs = sigma.log()
            log_b[active] = -0.5 * self.temper * (
                math.log(2 * math.pi) + 2 * logs + ((x - mu) / sigma) ** 2
            ).sum(-1)
            reg = logs.square().mean()
        pi = (
            self.initial_logits.softmax(-1).expand(len(z), -1)
            if prior is None
            else prior
        )
        filtered = filter_sequence(pi, q, dt_s, log_b, valid, fresh=active)
        grid = filtered.log_gamma.exp().reshape(*valid.shape, cfg.stages, cfg.regimes)
        return filtered, grid.sum(-1), grid.sum(-2), reg
