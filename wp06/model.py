"""Endpoint-anchored neural and first-passage remaining-life forecasts in seconds."""

from dataclasses import dataclass, replace
import torch
from torch import nn
from torch.nn import functional as F
from wp03.model import CoreConfig, FactorialHMM, Packet
from wp03.core import lse, tail_factor
from wp05.batch import pack
from wp05.fusion import Fusion
from wp05.observation import project
from wp05.pilot import OUT
from wp01.acquire import sha
import json


def quantiles(log_weights, mu, sd, probabilities=(0.05, 0.5, 0.95)):
    result = []
    for p in probabilities:
        z = torch.special.ndtri(mu.new_tensor(p))
        bound = mu + sd * z
        low, high = bound.amin(-1), bound.amax(-1)
        for _ in range(50):
            mid = (low + high) / 2
            c = (
                log_weights.exp() * torch.special.ndtr((mid[..., None] - mu) / sd)
            ).sum(-1)
            low = torch.where(c < p, mid, low)
            high = torch.where(c < p, high, mid)
        result.append(100 * ((low + high) / 2).exp())
    return torch.stack(result, -1)


@dataclass(frozen=True)
class Stream:
    tool: str
    references: tuple = ()
    events: frozenset = frozenset()
    time: float = 0
    condition: torch.Tensor | None = None
    fusion_history: dict | None = None
    posterior: torch.Tensor | None = None
    closed: bool = False


class Integrated(nn.Module):
    def __init__(
        self, mean_lifetime, fallback, arm="F1", regimes=3, *, source_components=None, extra=0
    ):
        super().__init__()
        self.fallback = fallback
        self.wear_state = None  # IT-004: optional wp09.wear_state.WearState (set after construction)
        self.life_filter = None  # IT-005: optional wp09.life_filter.LifeFilter (set after construction)
        if source_components is None:
            self.fusion = Fusion(arm)
            status = json.loads((OUT.parents[1] / "status/WP05.json").read_bytes())

            def load(name):
                path = OUT / name
                if (
                    sha(path)
                    != status["code_artifact_sha256"]["artifacts/wp05/" + name]
                ):
                    raise ValueError("Unreviewed fusion artifact")
                return torch.load(path, weights_only=True, map_location="cpu")

            self.fusion.load_state_dict(load(arm + ".pt"))
            self.map = load(arm + "-observation.pt")
        else:
            self.fusion, self.map = source_components
        self.fusion.requires_grad_(False).eval()
        self.hmm = FactorialHMM(CoreConfig(regimes=regimes), mean_lifetime)
        self.trunk = nn.Sequential(
            nn.Linear(139 + extra, 64), nn.GELU(), nn.Dropout(0.1)
        ).double()
        if extra:  # IT-004: extra wear-state inputs start with zero weight (the registered trunk at init)
            with torch.no_grad():
                self.trunk[0].weight[:, 139:] = 0
        self.heads = nn.ModuleList(nn.Linear(64, 2).double() for _ in range(4))

    def train(self, mode=True):
        super().train(mode)
        self.fusion.eval()
        return self

    @torch.no_grad()
    def encode(self, b):
        return self._encode(b)[0]

    @torch.no_grad()
    def _encode(self, b, stream=None, previous_time=0.0):
        times = b["times"]
        valid = b["valid"]
        c = b.get("c_event", times.new_zeros((*times.shape, 16))).float()
        ci = b.get(
            "c_interval", torch.cat((torch.zeros_like(c[:, :1]), c[:, :-1]), dim=1)
        )
        f = self.fusion(b, c, stream=stream)
        pkt = Packet(
            f["chi_pre"],
            c,
            f["status_context"],
            f["emission_quality"],
            f["quality_known"],
            f["emission_age_s"],
            f["seen"],
            f["seen"],
            f["fresh"],
            b.get("object_count", f["fresh"].sum(-1)),
        )
        encoded = (
            project(self.map, f["h"], f["active"]),
            pkt,
            ci,
            torch.diff(times, prepend=torch.full_like(times[:, :1], previous_time)),
            valid,
            f["readout_history"],
        )
        if self.wear_state is not None:  # IT-004: inputs of the causal wear-state descriptors
            if stream is not None:
                raise NotImplementedError("wear-state descriptors need whole causal sequences, not streaming steps")
            encoded = encoded + (f["h"], times, f["active"])
        return encoded, f["stream"]

    def predict(self, encoded, prior=None):
        z, p, ci, dt, valid, history = encoded[:6]
        desc = None
        if len(encoded) > 6:  # IT-004: wear-state descriptors shift the transition conditions and feed the trunk
            desc = self.wear_state(*encoded[6:8], valid, encoded[8])
            shift = self.wear_state.to_cond(desc)
            ci = ci + shift.to(ci.dtype)
            p = replace(p, conditions=p.conditions + shift.to(p.conditions.dtype))
            history = torch.cat((history.double(), desc), -1)
        filtered, d, o, reg = self.hmm(z, p, ci, dt, valid, prior=prior)
        cfg = self.hmm.config
        e = self.hmm.o_embed.weight.expand(*valid.shape, -1, -1)
        hidden = self.trunk(
            torch.cat(
                (
                    history.double()
                    .unsqueeze(-2)
                    .expand(*valid.shape, cfg.regimes, -1),
                    e,
                ),
                -1,
            )
        )
        raw = torch.stack([head(hidden) for head in self.heads], -3).flatten(-3, -2)
        mu, s = raw.unbind(-1)
        sd = 0.05 + 1.95 * s.sigmoid()
        lg = filtered.log_gamma
        # Future conditions held fixed at the current event settings.
        q = self.hmm.generator(p.conditions)
        t = q[..., :-1, :-1]
        stage = torch.linalg.solve(-t, torch.ones_like(mu).unsqueeze(-1)).squeeze(-1)
        gain = None
        if self.life_filter is not None:  # IT-005: learned recursive life filter; mixture shifted in log space
            raw_mean = 100 * (lg.exp() * (mu + sd.square() / 2).exp()).sum(-1)
            raw_var = 10000 * (lg.exp() * (2 * mu + 2 * sd.square()).exp()).sum(-1) - raw_mean.square()
            filt, gain = self.life_filter(raw_mean, raw_var, lg.exp(), p.fresh, dt, valid, desc)
            mu = mu + (filt / raw_mean.clamp_min(1e-6)).log()[..., None]
        mean = 100 * (lg.exp() * (mu + sd.square() / 2).exp()).sum(-1)
        second = 10000 * (lg.exp() * (2 * mu + 2 * sd.square()).exp()).sum(-1)
        return dict(
            filtered=filtered,
            gamma=lg.exp(),
            D=d,
            O=o,
            mu=mu,
            sd=sd,
            mean=mean,
            second_moment=second,
            variance=(second - mean.square()).clamp_min(0),
            passage_mean=100 * (lg.exp() * stage).sum(-1),
            q=q,
            regularizer=reg,
        ) | ({} if gain is None else dict(life_gain=gain))

    def forward_sequence(self, inputs):
        return self.predict(self.encode(inputs))

    def start_tool(self, tool):
        return Stream(tool)

    @torch.no_grad()
    def step(self, state, tool, packet, condition=None, preceding=None):
        if state.closed or tool != state.tool:
            raise ValueError("Closed or different lifecycle")
        if packet.event in state.events or packet.time < state.time:
            raise ValueError("Invalid stream order")
        cond = torch.zeros(16) if condition is None else condition
        prior = preceding if preceding is not None else state.condition
        prior = torch.zeros_like(cond) if prior is None else prior
        # Only first-four force references are needed by the causal physical transform.
        packed = pack([(*state.references, packet)], self.fallback)
        b = {
            key: (
                {k: v[:, -1:] for k, v in value.items()}
                if isinstance(value, dict)
                else value[:, -1:]
            )
            for key, value in packed.items()
        }
        b.update(c_event=cond[None, None], c_interval=prior[None, None])
        encoded, history = self._encode(b, state.fusion_history, state.time)
        out = self.predict(encoded, state.posterior)
        references = state.references
        if "F" in packet.readings and packet.op <= 4:
            references = (*references, packet)
        state = Stream(
            tool,
            references,
            state.events | {packet.event},
            packet.time,
            cond.clone(),
            history,
            out["gamma"][:, -1],
        )
        pred = {
            k: out[k][0, -1]
            for k in (
                "gamma",
                "D",
                "O",
                "mu",
                "sd",
                "mean",
                "second_moment",
                "variance",
                "passage_mean",
                "q",
            )
        }
        pred["quantiles"] = quantiles(out["filtered"].final[0], pred["mu"], pred["sd"])
        pred.update(passage_summary(pred["gamma"], pred["q"]))
        return state, pred

    def close_tool(self, state):
        if state.closed:
            raise ValueError("Already closed")
        return Stream(state.tool, closed=True), 0.0


def objective(
    out, remaining, mask, gap, phase, endpoint_kind="exact", lower_s=None, upper_s=None,
    consistency=0.0, late=0.0, late_s=600.0,
):
    """consistency, late (IT-002 fused run; 0 = registered objective):
    consistency * Huber of the change in point error between consecutive labelled events of a tool. Because the true
    RUL falls exactly with the clock (y_t = y_{t-1} - dtau), this equals Huber(yhat_t - yhat_{t-1} + dtau): it
    penalises forecasts that move against the RUL clock (jitter and compression toward mid-life RUL).
    late * Huber of the overestimation max(0, yhat - y) on events with y <= late_s: asymmetric late-life penalty."""
    f = out["filtered"]
    valid = f.valid
    lengths = valid.sum(1)
    real = lengths > 0
    if not real.any():
        raise ValueError("An objective requires at least one real event")
    idx = (lengths - 1).clamp_min(0)
    q = out["q"][torch.arange(len(idx)), idx]
    kinds = (
        [endpoint_kind] * len(q)
        if isinstance(endpoint_kind, str)
        else list(endpoint_kind)
    )
    if len(kinds) != len(q):
        raise ValueError("One endpoint kind is required per tool")
    contributions = []
    for kind in sorted(set(kinds)):
        take = real & real.new_tensor([k == kind for k in kinds])
        if not take.any():
            continue

        def selected(value):
            return (
                None
                if value is None
                else torch.broadcast_to(
                    torch.as_tensor(value, device=q.device), lengths.shape
                )[take]
            )

        if kind in ("interval", "bin"):
            factor = tail_factor(
                q[take], kind, lower_s=selected(lower_s), upper_s=selected(upper_s)
            )
        else:
            factor = tail_factor(q[take], kind, gap_s=selected(gap))
        contributions.append(lse(f.final[take] + factor, -1))
    endpoint = -torch.cat(contributions).mean()
    obs = -(f.log_likelihood[real] / lengths[real]).mean()
    keep = mask & valid & remaining.isfinite() & (remaining > 0)
    y = torch.where(keep, remaining / 100, 1.0).double()
    logp = torch.distributions.LogNormal(out["mu"], out["sd"]).log_prob(y[..., None])
    mix = -lse(f.log_gamma + logp, -1)
    error = F.huber_loss(out["mean"] / 100, y, reduction="none")
    count = keep.sum(1)
    eligible = count > 0
    expert = (
        (torch.where(keep, mix + 0.1 * error, 0.0).sum(1) / count.clamp_min(1))[
            eligible
        ].mean()
        if eligible.any()
        else out["mu"].sum() * 0
    )
    if consistency or late:
        expert = expert + extra_terms(out["mean"] / 100, y, keep, consistency, late, late_s / 100)
    hmm = obs + endpoint + 1e-4 * out["regularizer"]
    return {"hmm": hmm, "expert": expert, "joint": hmm + expert}[phase], obs + endpoint


def extra_terms(mean, y, keep, consistency, late, late_scaled):
    """Per-tool means of the clock-consistency and late-overestimation terms (scaled units: 100 s), averaged over
    tools that have the terms. mean, y: [B, N]; keep: labelled events."""
    total = mean.sum() * 0
    e = mean - y
    if consistency:
        n = keep.shape[1]
        idx = torch.arange(n, device=keep.device).expand_as(keep)
        last = torch.where(keep, idx, -1).cummax(1).values
        prev = F.pad(last[:, :-1], (1, 0), value=-1)
        pair = keep & (prev >= 0)
        d = e - torch.gather(e, 1, prev.clamp_min(0))
        c = F.huber_loss(d, torch.zeros_like(d), reduction="none")
        cnt = pair.sum(1)
        if (cnt > 0).any():
            total = total + consistency * (torch.where(pair, c, 0.0).sum(1) / cnt.clamp_min(1))[cnt > 0].mean()
    if late:
        near = keep & (y <= late_scaled)
        over = F.relu(e)
        c = F.huber_loss(over, torch.zeros_like(over), reduction="none")
        cnt = near.sum(1)
        if (cnt > 0).any():
            total = total + late * (torch.where(near, c, 0.0).sum(1) / cnt.clamp_min(1))[cnt > 0].mean()
    return total


def passage_summary(gamma, q, horizon_s=100.0):
    """Constant-condition absorption distribution for the positive-rate neural generator."""
    from scipy.linalg import expm
    from scipy.optimize import brentq
    import numpy as np

    t = q.detach().cpu().numpy()[:-1, :-1] / 100.0
    p = gamma.detach().cpu().numpy()

    def survival(s):
        return float((p @ expm(t * s)).sum())

    hi = max(1.0, float(p @ np.linalg.solve(-t, np.ones(len(t)))))
    while survival(hi) > 0.05:
        hi *= 2
    return dict(
        passage_quantiles_s=[
            brentq(lambda s: survival(s) - (1 - level), 0, hi)
            for level in (0.05, 0.5, 0.95)
        ],
        horizon_s=horizon_s,
        horizon_risk=max(0.0, min(1.0, 1 - survival(horizon_s))),
        unresolved_tail_mass=0.0,
    )
