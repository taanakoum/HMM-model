"""Online wear-state descriptors (RCA IT-004, owner's direction 2026-12-09).

Root cause H-006: the model cannot tell fast-wearing tools from slow ones, so its forecasts regress to the fleet
life. Wear rate predicts life, but single wear readouts are too noisy to resolve it. This module turns the
per-event wear readout (the fusion-phase wear head on the fusion state h) into causal descriptors that average the
evidence over each tool's history:

  level, rate   exponentially forgetting least squares of readout on time, shrunk toward the fleet rate r0 of the
                FIT tools (a closed-form steady-state Kalman/ridge estimate). The forgetting time tau and the
                prior strength kappa are learned.
  time to 110   (threshold - level) / rate, the physical first-passage estimate (label set v1 endpoint: 110 um).
  damage        a learned cumulative integral sum_i softplus(a . h_i + b) dt_i over the fused state; with a = 0 it
                is elapsed time, so it can only learn deviations from the clock.

Every descriptor at event t uses events i <= t only (causal). The descriptors feed the HMM transition conditions
(rate-dependent stage transitions, zero-initialised map) and the RUL trunk (zero-initialised extra columns), so a
new arm starts from the registered model. The wear head is trained in the fusion phase and frozen afterwards.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

DESCRIPTORS = 5
THRESHOLD_UM = 110.0


class WearState(nn.Module):
    def __init__(self, wear_head, d_h, prior_rate_um_per_ks, conditions=16, tau_s=3000.0, kappa=0.3):
        super().__init__()
        self.wear_head = wear_head  # trained in the fusion phase; frozen here
        self.wear_head.requires_grad_(False)
        self.register_buffer("r0", torch.tensor(float(max(prior_rate_um_per_ks, 1.0)), dtype=torch.float64))
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_s), dtype=torch.float64))
        self.log_kappa = nn.Parameter(torch.tensor(math.log(kappa), dtype=torch.float64))
        self.damage = nn.Linear(d_h, 1).double()
        nn.init.zeros_(self.damage.weight)
        nn.init.constant_(self.damage.bias, math.log(math.e - 1))  # softplus = 1: damage starts as elapsed time
        self.to_cond = nn.Linear(DESCRIPTORS, conditions).double()
        nn.init.zeros_(self.to_cond.weight)
        nn.init.zeros_(self.to_cond.bias)

    def readout(self, h):
        """Wear readout in um at every event (no gradient: the head is frozen after the fusion phase)."""
        with torch.no_grad():
            return 100.0 * self.wear_head(h.float()).squeeze(-1).double()

    def forward(self, h, times, valid, active):
        """h (B, N, d_h), times (B, N) s, valid/active (B, N) bool -> descriptors (B, N, DESCRIPTORS) float64.
        Readouts count only at active events (some modality fresh), like the wear head's training targets."""
        w = self.readout(h)
        t = times.double()
        use = (valid & active).double()
        n = t.shape[1]
        causal = torch.ones(n, n, dtype=torch.bool, device=t.device).tril()  # [t, i]: i <= t
        u = (t[:, None, :] - t[:, :, None]) / 1000.0  # (B, t, i) in ks, <= 0 for past events
        tau = self.log_tau.exp() / 1000.0
        a = torch.where(causal, (u / tau).clamp(max=0).exp(), 0.0) * use[:, None, :]
        s0 = a.sum(-1).clamp_min(1e-9)
        ub = (a * u).sum(-1) / s0
        wb = (a * w[:, None, :]).sum(-1) / s0
        cov = (a * (u - ub[..., None]) * (w[:, None, :] - wb[..., None])).sum(-1)
        var = (a * (u - ub[..., None]).square()).sum(-1)
        kappa = self.log_kappa.exp()
        rate = ((cov + kappa * self.r0) / (var + kappa)).clamp_min(1.0)  # um per ks, shrunk toward r0
        level = torch.where(a.sum(-1) > 0, wb - rate * ub, w)  # fitted readout at the current event (u = 0)
        ttf = ((THRESHOLD_UM - level) / rate).clamp(0.0, 20.0)  # ks to the threshold
        dt = torch.diff(t, prepend=t[:, :1]).clamp_min(0) / 1000.0
        step = F.softplus(self.damage(h.double()).squeeze(-1)) * dt * valid.double()
        damage = step.cumsum(-1)
        return torch.stack((level / 100.0, rate / 20.0, torch.log(rate / 20.0), ttf / 4.0, damage / 4.0), -1)
