"""First passage for externally specified operating conditions, in seconds."""

from dataclasses import dataclass
import torch

from .core import TIME_SCALE, check_generator, check_prior, log_kernel, lse, safe_log


@dataclass(frozen=True)
class Forecast:
    survival: torch.Tensor
    failure: torch.Tensor
    density_per_s: torch.Tensor
    restricted_mean_s: torch.Tensor
    mean_s: torch.Tensor | None
    unresolved_tail_mass: torch.Tensor


def _tail_mean(pi, q, reach):
    """Graph classification precedes linear solves, including unreachable closed classes."""
    t = q[:-1, :-1]
    edge = t.detach() > 0
    to_absorb = q[:-1, -1].detach() > 0
    for _ in range(len(pi)):
        reach = reach | (reach[:, None] & edge).any(0)
        to_absorb = to_absorb | (edge & to_absorb[None, :]).any(1)
    if (reach & ~to_absorb).any():
        # Solve for escape into nonabsorbing states on the subchain that can reach F.
        mass = pi[~to_absorb].sum()
        if to_absorb.any():
            sub = t[to_absorb][:, to_absorb]
            into_trap = t[to_absorb][:, ~to_absorb].sum(-1)
            mass = mass + pi[to_absorb] @ torch.linalg.solve(-sub, into_trap)
        return None, mass
    sub = t[reach][:, reach]
    mean = TIME_SCALE * (
        pi[reach] @ torch.linalg.solve(-sub, torch.ones_like(pi[reach]))
    )
    return mean, pi.new_zeros(())


def scheduled_forecast(pi, schedule, tail_q):
    """Sequence of (full generator, duration seconds); fixed tail_q from horizon onward."""
    if pi.ndim != 1 or tail_q.shape != (len(pi) + 1, len(pi) + 1):
        raise ValueError(
            "Forecast expects one joint posterior and matching tail generator"
        )
    check_prior(pi)
    check_generator(tail_q)
    state = safe_log(torch.cat((pi, pi.new_zeros(1))))
    restricted = pi.new_zeros(())
    s = len(pi)
    for q, duration in schedule:
        if q.shape != tail_q.shape:
            raise ValueError("Condition schedule changes state grid")
        check_generator(q)
        # Upper-right column is the exact integral of transient survival in scaled time.
        integral = q.new_zeros(q.shape)
        integral[:s, :s] = q[:s, :s]
        integral[:s, -1] = 1.0
        area = log_kernel(integral, duration)[:s, -1]
        restricted = restricted + TIME_SCALE * lse(state[:s] + area, 0).exp()
        state = lse(state[:, None] + log_kernel(q, duration), 0)
    log_survival = lse(state[:s], 0)
    survival = log_survival.exp()
    density = lse(state[:s] + safe_log(tail_q[:s, -1] / TIME_SCALE), 0).exp()
    relative = state[:s] - log_survival
    conditional_mean, tail_mass = _tail_mean(
        relative.exp(), tail_q, torch.isfinite(state[:s])
    )
    complete = (
        None if conditional_mean is None else restricted + survival * conditional_mean
    )
    return Forecast(
        survival, state[-1].exp(), density, restricted, complete, survival * tail_mass
    )


def first_passage(pi, q, horizon_s):
    return scheduled_forecast(pi, [(q, horizon_s)], q)
