"""Learned recursive life filter (RCA IT-005, owner's options 1 + 2, 2026-12-09).

The model keeps a latent estimate of the tool's total life L_t and forecasts RUL_t = max(L_t - tau_t, 1 s):

    L_t = L_{t-1} + g_t * (Lraw_t - L_{t-1}),   Lraw_t = tau_t + raw mixture mean_t,   L_0 = fleet mean life

This is a learned version of the post-hoc M3 clock filter (yhat_t = yhat_{t-1} - dtau + g (raw_t - (yhat_{t-1} - dtau))
is the same update written in RUL), with a gain g_t in (0, 1) learned from the evidence at each event: which
modalities are fresh, the HMM stage probabilities, the spread of the raw forecast, the time step and, when present, the
wear-state descriptors. With a steady life estimate the RUL falls exactly with the clock; the life estimate moves
toward each tool's own life as evidence accumulates (root cause H-006: the error is mostly a per-tool life offset).

The filtered RUL is applied by shifting every mixture component's log-mean by log(filtered / raw), so the forecast
stays a neural mixture (invariant) and its spread is unchanged in log space. Causal: L_t uses events <= t only.
Invalid (padding) events carry L_{t-1} unchanged.
"""

import math

import torch
from torch import nn


class LifeFilter(nn.Module):
    def __init__(self, states, descriptors, prior_life_s, gain=0.3):
        super().__init__()
        self.descriptors = descriptors
        self.register_buffer("prior", torch.tensor(float(prior_life_s), dtype=torch.float64))
        width = 3 + states + 2 + descriptors  # fresh flags, stage probabilities, log cv, log1p(dt), descriptors
        self.gain = nn.Sequential(nn.Linear(width, 16), nn.GELU(), nn.Linear(16, 1)).double()
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.constant_(self.gain[-1].bias, math.log(gain / (1 - gain)))

    def forward(self, raw_mean_s, raw_var, gamma, fresh, dt_s, valid, desc=None):
        """All (B, N, ...) tensors -> (filtered RUL (B, N) s, gain (B, N)).

        Padding events (valid False) may carry any values, including a large negative dt (times are 0 there): every
        feature is made finite at them and their gain is 0, because torch.where passes NaN back from the branch it
        does not select (IT-006: NaN gradients at the first expert step of IT-005).
        """
        dt = torch.nan_to_num(dt_s.double(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0)  # padding: times 0, dt < 0
        tau = dt.cumsum(1)
        mean_d = torch.where(valid, raw_mean_s.detach().double(), torch.ones_like(raw_mean_s, dtype=torch.float64))
        var_d = torch.where(valid, raw_var.detach().double(), torch.ones_like(raw_var, dtype=torch.float64))
        cv = (var_d.clamp_min(1.0).sqrt() / mean_d.clamp_min(1.0)).clamp_min(1e-3)  # gain feature: no gradient
        parts = [fresh.double(), gamma.double(), cv.log()[..., None], torch.log1p(dt / 100)[..., None]]
        if self.descriptors:
            parts.append(desc.double())
        x = torch.where(valid[..., None], torch.cat(parts, -1), 0.0)
        g = torch.where(valid, torch.sigmoid(self.gain(x).squeeze(-1)), 0.0)
        raw_mean_s = torch.where(valid, raw_mean_s.double(), 0.0)
        raw_life = tau + raw_mean_s
        life = self.prior.expand(raw_mean_s.shape[0])
        out = []
        for t in range(raw_mean_s.shape[1]):
            step = life + g[:, t] * (raw_life[:, t] - life)
            life = torch.where(valid[:, t], step, life)
            out.append(life)
        filtered = (torch.stack(out, 1) - tau).clamp_min(1.0)
        return filtered, g
