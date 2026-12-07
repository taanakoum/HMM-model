"""Direct-phase fusion on causal packet histories. No endpoints enter forward."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from wp04.adapters import TokenAdapters, CoordinateScale


def gather_time(x, idx):
    return x[torch.arange(len(x), device=x.device)[:, None], idx.clamp_min(0)]


F2_CHUNK = 16  # active events per Path-B call: fixed so results never depend on how many events a batch holds


def masked_softmax(logits, mask):
    """Softmax over the last axis restricted to `mask`; all-masked rows give zeros (never NaN)."""
    any_ = mask.any(-1, keepdim=True)
    z = logits.masked_fill(~mask, -torch.inf)
    z = torch.where(any_, z, torch.zeros_like(z))
    w = torch.softmax(z - z.amax(-1, keepdim=True).detach(), -1)
    return torch.where(mask & any_, w, torch.zeros_like(w))


def latest(fresh, capture):
    """Latest available capture wins; stable event order breaks ties."""
    captures = torch.where(fresh, capture, -torch.inf)
    cumulative = captures.cummax(1).values
    index = torch.arange(capture.shape[1], device=capture.device)[None, :]
    return torch.where(fresh & (capture == cumulative), index, -1).cummax(1).values


class Fusion(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ("F0", "F1", "F2", "F2r"):
            raise ValueError("Unknown fusion arm")
        self.arm = arm
        self.adapters = TokenAdapters()
        self.qscale = nn.ModuleList([CoordinateScale(5) for _ in range(3)])
        self.queries = nn.Parameter(torch.randn(3, 2, 64) * 0.02)
        self.pool = nn.ModuleList(
            [nn.MultiheadAttention(64, 4, batch_first=True) for _ in range(3)]
        )
        self.pool_norm = nn.ModuleList([nn.LayerNorm(64) for _ in range(3)])
        self.gate = nn.Sequential(nn.Linear(77, 16), nn.GELU(), nn.Linear(16, 1))
        self.empty = nn.Parameter(torch.zeros(3, 64))
        self.empty_readout = nn.Parameter(torch.zeros(64))
        self.history = nn.Sequential(nn.Linear(198, 32), nn.GELU(), nn.Linear(32, 32))
        self.mod = nn.Embedding(3, 64)
        self.status = nn.Embedding(3, 64)
        self.age = nn.Linear(2, 64)
        self.quality = nn.Linear(10, 64)
        self.context = nn.Linear(224, 64)
        if arm == "F1":
            self.bottleneck = nn.Parameter(torch.randn(4, 64) * 0.02)
            self.cross = nn.MultiheadAttention(64, 4, dropout=0.1, batch_first=True)
            self.qnorm = nn.LayerNorm(64)
            self.knorm = nn.LayerNorm(64)
            self.ff = nn.Sequential(
                nn.LayerNorm(64),
                nn.Linear(64, 128),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(128, 64),
                nn.Dropout(0.1),
            )
            self.blend = nn.Parameter(torch.tensor(-3.0))
            self.norm = nn.LayerNorm(64)
        if arm in ("F2", "F2r"):
            # VLT-HMM M3 (spec §19, RCA IT-022). Path A: e = w^T tanh(W z + U r_meta) (+ log rho for F2r), masked
            # softmax over fresh modalities. Path B: one query (pooled force if fresh, else fallback + W_f z_alpha)
            # attends over the content of fresh modalities and, as conditioning only, the latest earlier summary of
            # each seen but not fresh modality (with an age embedding); count bias -log N_valid per modality.
            self.f2_w = nn.Linear(64, 32)
            self.f2_u = nn.Linear(13, 32, bias=False)
            self.f2_v = nn.Linear(32, 1, bias=False)
            self.f2_fallback = nn.Parameter(torch.zeros(64))
            self.f2_wf = nn.Linear(64, 64, bias=False)
            self.f2_hist = nn.Linear(1, 64)
            self.f2_kind = nn.Embedding(2, 64)  # 0 fresh content, 1 earlier summary
            self.f2_attn = nn.MultiheadAttention(64, 4, dropout=0.1, batch_first=True)
            self.f2_drop = nn.Dropout(0.1)
            self.f2_norm = nn.LayerNorm(64)
            self.f2_proj = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 64))
            self.f2_out = nn.LayerNorm(64)
        self.regime = nn.Parameter(torch.zeros(16))
        self.direct = nn.Sequential(
            nn.Linear(139, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 2)
        )
        self.aux = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(84, 64), nn.GELU(), nn.Linear(64, 2))
                for _ in range(3)
            ]
        )

    def fit_scales(self, by_tool, units):
        for k, name in zip("FIT", ("force", "image", "text")):
            self.adapters.scales[name].fit(
                {u: (b["x"][k], b["mask"][k][..., None]) for u, b in by_tool.items()},
                units,
            )
        self.adapters.scales["physical"].fit(
            {u: (b["physical"], b["physical"].isfinite()) for u, b in by_tool.items()},
            units,
        )
        for m, sc in enumerate(self.qscale):
            sc.fit(
                {
                    u: (b["quality"][:, :, m], b["quality"][:, :, m].isfinite())
                    for u, b in by_tool.items()
                },
                units,
            )

    def forward(self, b, conditions=None, stream=None):
        valid = b["valid"]
        B, N = valid.shape
        x, mask = b["x"], b["mask"]
        adapted = self.adapters(
            x["F"],
            mask["F"],
            x["I"],
            mask["I"],
            x["T"],
            mask["T"],
            b["physical"],
            b["physical"].isfinite(),
            b["reference"],
            b["axes"],
        )
        values = []
        fresh = []
        content = []
        for m, (tokens, token_mask) in enumerate(adapted.values()):
            on = token_mask.any(-1) & valid
            fresh.append(on)
            content.append((tokens, token_mask))
            v = tokens.new_zeros((B, N, 2, 64))
            if on.any():
                q = self.queries[m].expand(int(on.sum()), -1, -1)
                src = tokens[on]
                attn = self.pool[m](
                    q, src, src, key_padding_mask=~token_mask[on], need_weights=False
                )[0]
                v[on] = self.pool_norm[m](q + attn)
            values.append(v)
        v = torch.stack(values, 2)
        z = v.mean(-2)
        fresh = torch.stack(fresh, -1)
        qraw = b["quality"]
        times = b["times"].float()
        pres = []
        posts = []
        preages = []
        postages = []
        before = []
        ever = []
        qs = []
        ks = []
        scores = []
        captures, qualities = [], []
        for m in range(3):
            cap = b["capture"][:, :, m]
            local_z = z[:, :, m]
            raw_q = qraw[:, :, m]
            current_fresh = fresh[:, :, m]
            if stream is not None:
                # Virtual first slot carries the latest capture for this modality.
                # Its pooled content has already passed through the encoder.
                if N != 1:
                    raise ValueError("Streaming fusion expects one new event")
                cap = torch.cat((stream["capture"][:, :, m], cap), 1)
                local_z = torch.cat((stream["content"][:, :, m], local_z), 1)
                raw_q = torch.cat((stream["quality"][:, :, m], raw_q), 1)
                current_fresh = torch.cat((stream["seen"][:, :, m], current_fresh), 1)
            ix = latest(current_fresh, cap)
            prev = F.pad(ix[:, :-1], (1, 0), value=-1)
            if stream is not None:
                ix, prev = ix[:, -1:], prev[:, -1:]
            for ids, summ, ages, flags in (
                (prev, pres, preages, before),
                (ix, posts, postages, ever),
            ):
                seen = ids >= 0
                flags.append(seen)
                summ.append(
                    torch.where(
                        seen[..., None], gather_time(local_z, ids), self.empty[m]
                    )
                )
                age = torch.where(
                    seen, b["times"] - gather_time(cap, ids), 0.0
                ).clamp_min(0)
                ages.append(torch.log1p(age.float() / 100))
            # Current measurement quality governs its gate, including delayed objects.
            ii = torch.where(
                fresh[:, :, m],
                torch.arange(N, device=ix.device) + int(stream is not None),
                ix,
            )
            raw = gather_time(raw_q, ii)
            known = (ii >= 0)[..., None] & raw.isfinite()
            qs.append(self.qscale[m](raw, known))
            ks.append(known)
            history_q = gather_time(raw_q, ix)
            captures.append(gather_time(cap, ix))
            qualities.append(history_q)
            ok = history_q.isfinite() & (ix >= 0)[..., None]
            scores.append(
                torch.where(
                    ok.any(-1),
                    1
                    - torch.where(ok, history_q, 0.0).sum(-1) / ok.sum(-1).clamp_min(1),
                    -1.0,
                )
            )
        post = torch.stack(posts, 2)
        post_age = torch.stack(postages, -1)
        seen = torch.stack(ever, -1)

        def hist(summaries, ages, flags):
            return self.history(
                torch.cat(
                    (*summaries, torch.stack(ages, -1), torch.stack(flags, -1)), dim=-1
                )
            )

        chi_pre = hist(pres, preages, before)
        chi_post = hist(posts, postages, ever)
        qa = torch.stack(qs, 2)
        known = torch.stack(ks, 2)
        age = torch.where(
            fresh,
            torch.log1p(
                (b["times"][..., None] - b["capture"]).clamp_min(0).float() / 100
            ),
            post_age,
        )
        st = (
            self.mod.weight
            + self.status(seen.long() + fresh.long())
            + self.age(torch.stack((age, seen), -1))
            + self.quality(torch.cat((qa, known), -1))
        )
        context = self.context(torch.cat((st.flatten(-2), chi_pre), -1))
        g = self.gate(
            torch.cat(
                (z, qa, known, age[..., None], seen[..., None], fresh[..., None]), -1
            )
        ).squeeze(-1)
        active = fresh.any(-1)
        weights = torch.zeros_like(g)
        if active.any():
            weights[active] = (
                g[active].masked_fill(~fresh[active], -torch.inf).softmax(-1)
            )
        h0 = (weights[..., None] * z).sum(-2)
        h = h0
        diag = {}
        if self.arm in ("F2", "F2r"):
            h, weights, diag = self.f2(z, content, fresh, seen, post, post_age, qa, known, age, g, active)
        if self.arm == "F1":
            cross = b["interaction"] & (fresh.sum(-1) >= 2)
            inter = torch.zeros_like(h0)
            if cross.any():
                q = self.bottleneck + context[cross][:, None, :]
                keys = self.knorm(v[cross].flatten(1, 2))
                bias = (
                    F.logsigmoid(g[cross])
                    .masked_fill(~fresh[cross], -torch.inf)
                    .repeat_interleave(2, -1)
                )
                bias = bias[:, None, None, :].expand(-1, 4, 4, -1).reshape(-1, 4, 6)
                q = (
                    q
                    + self.cross(
                        self.qnorm(q), keys, keys, attn_mask=bias, need_weights=False
                    )[0]
                )
                inter[cross] = (q + self.ff(q)).mean(1)
            h = torch.where(
                active[..., None], self.norm(h0 + self.blend.sigmoid() * inter), 0.0
            )
        idx = latest(active, b["times"])
        last = torch.where(
            (idx >= 0)[..., None],
            gather_time(h, idx),
            self.empty_readout if stream is None else stream["last"],
        )
        cond = h.new_zeros(B, N, 16) if conditions is None else conditions
        clock = torch.log1p(times / 100)[..., None]
        qual = torch.stack(scores, -1)
        direct = self.direct(
            torch.cat(
                (
                    last,
                    chi_post,
                    cond,
                    clock,
                    post_age,
                    seen,
                    qual,
                    seen.any(-1, keepdim=True),
                    self.regime.expand(B, N, -1),
                ),
                -1,
            )
        )
        aux = torch.stack(
            [
                self.aux[m](
                    torch.cat(
                        (
                            post[:, :, m],
                            cond,
                            clock,
                            post_age[:, :, m, None],
                            seen[:, :, m, None],
                            qual[:, :, m, None],
                        ),
                        -1,
                    )
                )
                for m in range(3)
            ],
            2,
        )
        return dict(
            **diag,
            h=h,
            active=active,
            fresh=fresh,
            weights=weights,
            reliability=torch.where(fresh, g.sigmoid(), 0.0),
            chi_pre=chi_pre,
            chi_post=chi_post,
            status_context=context,
            emission_quality=qa,
            quality_known=known,
            emission_age_s=100 * age.double().expm1(),
            stream=dict(
                content=post[:, -1:],
                seen=seen[:, -1:],
                capture=torch.stack(captures, -1)[:, -1:],
                quality=torch.stack(qualities, 2)[:, -1:],
                last=last[:, -1:],
            ),
            readout_history=torch.cat(
                (
                    last,
                    chi_post,
                    cond,
                    clock,
                    post_age,
                    seen,
                    qual,
                    seen.any(-1, keepdim=True),
                ),
                -1,
            ),
            last=last,
            seen=seen,
            direct=direct,
            aux=aux,
        )


def _f2_path(self, z, content, fresh, seen, post, post_age, qa, known, age, g, active):
    """F2 (spec §19.1-19.3). Returns (h, alpha, diagnostics); h is zero on events without fresh evidence."""
    B, N = active.shape
    r_meta = torch.cat((qa, known.to(qa.dtype), age[..., None], seen[..., None].to(qa.dtype),
                        fresh[..., None].to(qa.dtype)), -1)
    e = self.f2_v(torch.tanh(self.f2_w(z) + self.f2_u(r_meta))).squeeze(-1)
    if self.arm == "F2r":
        e = e + F.logsigmoid(g)
    alpha = masked_softmax(e, fresh)
    z_alpha = (alpha[..., None] * z).sum(-2)
    h = z_alpha.new_zeros((B, N, 64))
    fallback_used = torch.zeros_like(active)
    n_valid = torch.zeros((B, N, 3), dtype=torch.long, device=z.device)
    if active.any():
        idx = active.nonzero(as_tuple=True)
        # sequence entries: content of every modality (masked unless fresh) + one earlier summary per modality
        parts, masks, mods, kinds = [], [], [], []
        for m, (items, imask) in enumerate(content):
            parts.append(items[idx])
            masks.append(imask[idx] & fresh[idx][:, m, None])
            mods.append(torch.full((items.shape[-2],), m, device=z.device))
            kinds.append(torch.zeros(items.shape[-2], dtype=torch.long, device=z.device))
        hist = (post + self.f2_hist(post_age[..., None].to(post.dtype)))[idx]  # full grid, then select
        parts.append(hist)
        masks.append(seen[idx] & ~fresh[idx])
        mods.append(torch.arange(3, device=z.device))
        kinds.append(torch.ones(3, dtype=torch.long, device=z.device))
        seq = torch.cat(parts, 1) + self.f2_kind(torch.cat(kinds))
        smask = torch.cat(masks, 1)
        mod = torch.cat(mods)
        onehot = F.one_hot(mod, 3).to(seq.dtype)                                 # (L, 3)
        count = smask.to(seq.dtype) @ onehot                                      # (n, 3) valid entries per modality
        bias = -(count.clamp_min(1).log() @ onehot.T)                             # count bias per entry
        if self.arm == "F2r":
            bias = bias + F.logsigmoid(g[idx]) @ onehot.T
        bias = bias.masked_fill(~smask, -torch.inf)
        force_on = fresh[idx][:, 0]
        fallback = (self.f2_fallback + self.f2_wf(z_alpha))[idx]  # full grid, then select
        anchor = torch.where(force_on[:, None], z[idx][:, 0], fallback)
        outs = []
        n = len(anchor)
        za = z_alpha[idx]
        for i in range(0, n, F2_CHUNK):  # fixed-size chunks: batch-size invariant (causality probe)
            a, s, bi, zi = anchor[i:i + F2_CHUNK], seq[i:i + F2_CHUNK], bias[i:i + F2_CHUNK], za[i:i + F2_CHUNK]
            k = len(a)
            if k < F2_CHUNK:
                pad = F2_CHUNK - k
                a = torch.cat((a, a.new_zeros((pad, 64))))
                zi = torch.cat((zi, zi.new_zeros((pad, 64))))
                s = torch.cat((s, s.new_zeros((pad, *s.shape[1:]))))
                bi = torch.cat((bi, torch.zeros((pad, bi.shape[1]), dtype=bi.dtype, device=bi.device)))
            mask = bi[:, None, None, :].expand(-1, 4, 1, -1).reshape(-1, 1, bi.shape[1])
            o = self.f2_attn(a[:, None], s, s, attn_mask=mask, need_weights=False)[0][:, 0]
            z_tc = self.f2_norm(a + self.f2_drop(o))
            outs.append(self.f2_out(self.f2_proj(torch.cat((zi, z_tc), -1)))[:k])
        h[idx] = torch.cat(outs)
        fallback_used[idx] = ~force_on
        n_valid[idx] = count.round().long()
    return h, alpha, dict(f2_alpha=alpha, f2_fallback_used=fallback_used, f2_valid_counts=n_valid)


Fusion.f2 = _f2_path


def distribution(raw):
    mu, r = raw.unbind(-1)
    sd = 0.05 + 1.95 * r.sigmoid()
    return mu, sd, 100 * (mu + 0.5 * sd.square()).exp()


def losses(out, target, query):
    def loss(raw, include, auxiliary=False):
        mu, sd, mean = distribution(raw)
        y = target[..., None].expand_as(mu) if auxiliary else target
        keep = include & y.isfinite() & (y > 0)
        scaled = torch.where(keep, y / 100, 1.0)
        ly = scaled.log()
        nll = (
            ly
            + sd.log()
            + 0.5 * math.log(2 * math.pi)
            + 0.5 * ((ly - mu) / sd).square()
        )
        value = (
            nll
            if auxiliary
            else nll + 0.1 * F.huber_loss(mean / 100, scaled, reduction="none")
        )
        count = keep.sum(1)
        per = torch.where(keep, value, 0.0).sum(1) / count.clamp_min(1)
        return per[count > 0].mean() if (count > 0).any() else raw.sum() * 0

    return loss(out["direct"], query) + 0.2 * loss(
        out["aux"], query[..., None] & out["seen"], True
    )
