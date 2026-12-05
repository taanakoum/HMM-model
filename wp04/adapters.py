"""Fold-local, tool-balanced token scaling and trainable 64-wide adapters."""

import torch
from torch import nn


class CoordinateScale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("sd", torch.ones(width))
        self.register_buffer("known", torch.zeros(width, dtype=torch.bool))
        self.fit_scope = ()

    def get_extra_state(self):
        return self.fit_scope

    def set_extra_state(self, state):
        self.fit_scope = tuple(state)

    @torch.no_grad()
    def fit(self, by_tool, training_units):
        units = tuple(sorted(training_units))
        if not units or len(set(units)) != len(units) or set(units) != set(by_tool):
            raise ValueError("Scaling input differs from declared training units")
        means = []
        variances = []
        for u in units:
            values, mask = by_tool[u]
            if values.shape[-1] != len(self.mean):
                raise ValueError("Incompatible scaling width")
            mask = torch.broadcast_to(mask, values.shape).reshape(-1, len(self.mean))
            x = values.double().reshape_as(mask)
            if not torch.isfinite(x[mask]).all():
                raise ValueError("Nonfinite measured coordinate")
            n = mask.sum(0)
            avg = torch.where(mask, x, 0.0).sum(0) / n.clamp(min=1)
            means.append(avg.masked_fill(n == 0, torch.nan))
            variances.append(
                torch.where(mask, (x - avg).square(), 0.0).sum(0) / n.clamp(min=1)
            )
        m = torch.stack(means)
        mu = m.nanmean(0)
        var = (torch.stack(variances) + (m - mu).square()).nanmean(0)
        self.known.copy_(mu.isfinite())
        self.mean.copy_(torch.nan_to_num(mu))
        self.sd.copy_(torch.where(self.known, var.sqrt().clamp(min=1e-4), 1.0))
        self.fit_scope = units

    def forward(self, x, mask):
        if not self.fit_scope:
            raise RuntimeError("Fit fold-local scaling before transformation")
        mask = mask & self.known
        return torch.where(
            mask, (torch.where(mask, x, self.mean) - self.mean) / self.sd, 0.0
        )


def residual_ffn():
    return nn.Sequential(
        nn.LayerNorm(64), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64)
    )


class TokenAdapters(nn.Module):
    def __init__(self):
        super().__init__()
        sizes = {"force": 256, "image": 384, "text": 1024}
        self.scales = nn.ModuleDict(
            {k: CoordinateScale(v) for k, v in {**sizes, "physical": 60}.items()}
        )
        self.proj = nn.ModuleDict(
            {
                k: nn.Sequential(nn.Linear(v, 64), nn.LayerNorm(64))
                for k, v in sizes.items()
            }
        )
        self.types = nn.Embedding(3, 64)
        self.force_types = nn.Embedding(3, 64)
        self.axis = nn.Embedding(3, 64)
        self.bin = nn.Embedding(4, 64)
        self.spatial = nn.Embedding(9, 64)
        self.axis_feature = nn.Sequential(
            nn.Linear(35, 32), nn.GELU(), nn.Linear(32, 64)
        )
        self.cross_feature = nn.Sequential(
            nn.Linear(24, 32), nn.GELU(), nn.Linear(32, 64)
        )
        self.mix = nn.TransformerEncoderLayer(
            64, 4, 128, 0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.refine = nn.ModuleDict({k: residual_ffn() for k in ("image", "text")})

    def forward(
        self,
        force,
        fmask,
        image,
        imask,
        text,
        tmask,
        physical,
        known,
        reference,
        axis_available,
    ):
        # Leading dimensions are batch and event, or a flat list of events.
        fmask = fmask & axis_available[..., None]
        pairs = axis_available[..., [0, 0, 1]] & axis_available[..., [1, 2, 2]]
        known = known & torch.cat(
            (
                axis_available.repeat_interleave(16, -1),
                pairs,
                pairs,
                axis_available,
                axis_available,
            ),
            -1,
        )
        z = self.proj["force"](self.scales["force"](force, fmask[..., None]))
        z = (
            z
            + self.types.weight[0]
            + self.force_types.weight[0]
            + self.axis.weight[:, None]
            + self.bin.weight
        )
        z = z.flatten(-3, -2)
        p = self.scales["physical"](physical, known)
        known = known & self.scales["physical"].known
        shape = (*p.shape[:-1], 3, 16)
        reference = torch.where(
            known[..., :48].reshape(shape).any(-1, keepdim=True), reference, 0.0
        )
        axis = self.axis_feature(
            torch.cat(
                (p[..., :48].reshape(shape), known[..., :48].reshape(shape), reference),
                -1,
            )
        )
        cross = self.cross_feature(torch.cat((p[..., 48:], known[..., 48:]), -1))
        force = torch.cat(
            (
                z,
                axis
                + self.axis.weight
                + self.types.weight[0]
                + self.force_types.weight[1],
                (cross + self.types.weight[0] + self.force_types.weight[2]).unsqueeze(
                    -2
                ),
            ),
            -2,
        )
        fmask = torch.cat(
            (
                fmask.flatten(-2),
                known[..., :48].reshape(shape).any(-1),
                known[..., 48:].any(-1, keepdim=True),
            ),
            -1,
        )
        flat = force.reshape(-1, 16, 64)
        mask = fmask.reshape(-1, 16)
        active = mask.any(-1)
        mixed = torch.zeros_like(flat)
        if active.any():
            mixed[active] = self.mix(flat[active], src_key_padding_mask=~mask[active])
        result = {
            "force": (
                mixed.reshape_as(force).masked_fill(~fmask[..., None], 0.0),
                fmask,
            )
        }
        for kind, x, m, typ in (("image", image, imask, 1), ("text", text, tmask, 2)):
            u = (
                self.proj[kind](self.scales[kind](x, m[..., None]))
                + self.types.weight[typ]
            )
            if kind == "image":
                u = u + self.spatial.weight
            result[kind] = (
                (u + self.refine[kind](u)).masked_fill(~m[..., None], 0.0),
                m,
            )
        return result
