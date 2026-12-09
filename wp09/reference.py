"""Idea 2 (registered 2026-11-28, arm A1r): each tool's encoder embeddings measured against its own early life.

Contract 17.2 already gives the 60 hand-crafted force statistics a causal prefix reference: the
componentwise median of the tool's first q=4 logical operations, using only operations before the
current event, with a training-tool fallback until one exists. This module applies the SAME rule to
the frozen encoder outputs (Mantis force tokens, DINOv2 photo tokens, Qwen report vector):

  reference_k(t) = median over the tool's visible modality-k readings delivered at operations <= q
                   and BEFORE event t (j < t), per token position; frozen once operation q has passed;
                   training-tool fallback (tool-balanced median of early references) where none exists.

The model keeps every absolute token and adds one RELATIVE token per absolute token,
  rel = W clip(scale(x) - scale(reference), +-10) + kind/status (+ axis/bin or patch) embeddings,
with W the weight of the absolute token's own input projection (shared; no bias, no LayerNorm on the
difference: +384 parameters in total). Because scale() is per-coordinate affine, scale(x) - scale(r)
= (x - r) / sd: a tool-constant offset in the embeddings (insert batch, clamping, lighting, camera pose)
cancels EXACTLY, the token is zero when nothing changed, and the size of the change (the wear
signal) is kept.

Causality and outages: references are rebuilt from the packed view itself, so a reading hidden by
an outage view never enters them, and the current event never enters its own reference.
"""

import math

import numpy as np
import torch
from torch import nn

from wp04.adapters import TokenAdapters
from wp05.batch import SHAPES, pack
from wp05.fusion import Fusion

Q = 4  # contract 17.2: reference collection opportunities are the first 4 logical operations
CLIP = 10.0  # bound on |scale(x) - scale(ref)| in training-sd units (audit 2026-11-28, finding M6)
KINDS = "FIT"
STATUS = {"fallback": 0, "partial": 1, "frozen": 2}


def _median(pool):
    """Componentwise median per token position over a list of (x (*T, d), m (*T,)); (ref, known)."""
    x = np.stack([p[0] for p in pool]).astype(np.float64)
    m = np.stack([p[1] for p in pool])
    known = m.any(0)
    with np.errstate(all="ignore"):
        x = np.where(m[..., None], x, np.nan)
        ref = np.nanmedian(x, 0) if known.any() else np.zeros(x.shape[1:])
    return np.nan_to_num(np.where(known[..., None], ref, 0.0)).astype(np.float32), known


def _reading(k, r):
    """(x, token mask) of one reading; force tokens of unavailable axes are not observations."""
    x, m = np.asarray(r.payload["x"], np.float32), np.asarray(r.payload["mask"], bool)
    if k == "F":
        m = m & np.asarray(r.payload["axes"], bool)[:, None]
    return x, m


def _early_pool(trace, k):
    """Visible modality-k readings of one trace delivered at operations <= Q, in event order."""
    out = []
    for p in trace:
        r = p.readings.get(k)
        if r is not None and p.op <= Q:
            out.append(_reading(k, r))
    return out


def prefix_reference(traces):
    """Per-event references of each modality, built causally from the traces themselves.

    Returns numpy arrays: x[k] (B, N, *SHAPES[k]), mask[k] (B, N, *SHAPES[k][:-1]) (False where the
    tool has no reference at that token position yet: the model uses the training fallback there),
    status (B, N, 3) in STATUS."""
    b, n = len(traces), max(map(len, traces))
    x = {k: np.zeros((b, n, *s), np.float32) for k, s in SHAPES.items()}
    mask = {k: np.zeros((b, n, *s[:-1]), bool) for k, s in SHAPES.items()}
    status = np.zeros((b, n, 3), np.int64)
    for i, tr in enumerate(traces):
        for m, k in enumerate(KINDS):
            pool, cur = [], None
            for j, p in enumerate(tr):
                # reference for event j: strictly earlier readings only (contract 17.2, j < t)
                if pool:
                    if cur is None:
                        cur = _median(pool)
                    x[k][i, j], mask[k][i, j] = cur
                    status[i, j, m] = STATUS["frozen"] if p.op > Q else STATUS["partial"]
                r = p.readings.get(k)
                if r is not None and p.op <= Q:
                    pool.append(_reading(k, r))
                    cur = None
    return dict(x=x, mask=mask, status=status)


def fallback(traces_by_tool):
    """Tool-balanced training fallback: per-tool early-reference medians, then their median across tools.

    traces_by_tool: {tool: natural-view training trace} of the FIT tools only."""
    out = {}
    for k, s in SHAPES.items():
        per_tool = [_median(pool) for pool in (_early_pool(tr, k) for tr in traces_by_tool.values()) if pool]
        if per_tool:
            out[k] = _median(per_tool)
        else:
            out[k] = (np.zeros(s, np.float32), np.zeros(s[:-1], bool))
    return out


def pack_ref(traces, fb, refs=None):
    """wp05.batch.pack plus the causal embedding references (b["ref"]); `refs` = prefix_reference(traces)
    when already computed (it depends on the traces only, not on the fit)."""
    b = pack(traces, fb)
    r = refs if refs is not None else prefix_reference(traces)
    b["ref"] = dict(x={k: torch.from_numpy(v) for k, v in r["x"].items()},
                    mask={k: torch.from_numpy(v) for k, v in r["mask"].items()},
                    status=torch.from_numpy(r["status"]))
    return b


class RefAdapters(TokenAdapters):
    """TokenAdapters that append one relative token per absolute force/photo/report token."""

    def __init__(self):
        super().__init__()
        for k, s in SHAPES.items():
            self.register_buffer(f"fallback_{k}", torch.zeros(s))
            self.register_buffer(f"fallback_known_{k}", torch.zeros(s[:-1], dtype=torch.bool))
        self.rel_kind = nn.Embedding(3, 64)
        self.rel_status = nn.Embedding(3, 64)
        self._ref = None

    @torch.no_grad()
    def set_fallback(self, fb):
        for k, (v, known) in fb.items():
            getattr(self, f"fallback_{k}").copy_(torch.as_tensor(v))
            getattr(self, f"fallback_known_{k}").copy_(torch.as_tensor(known))

    def _relative(self, kind, x, m, r, rk):
        """W clip(scale(x) - scale(r)) where both are known; exactly invariant to tool-constant offsets.

        The difference is bounded at +-CLIP training standard deviations: the relative token has no LayerNorm (it
        would erase the size of the change), and a coordinate with near-zero training variance (sd floor 1e-4)
        could otherwise feed the attention pooling arbitrarily large values for a new tool."""
        both = (m & rk)[..., None]
        sc = self.scales[kind]
        d = torch.where(both, (sc(x, both) - sc(r, both)).clamp(-CLIP, CLIP), 0.0)
        return torch.nn.functional.linear(d, self.proj[kind][0].weight)

    def forward(self, force, fmask, image, imask, text, tmask, physical, known, reference, axis_available):
        out = super().forward(force, fmask, image, imask, text, tmask, physical, known, reference,
                              axis_available)
        if self._ref is None:
            raise RuntimeError("A1r needs embedding references: pack with wp09.reference.pack_ref")
        ref = self._ref
        status = ref["status"]
        lead = force.shape[:-3]
        for m, (k, kind, x, mk) in enumerate((("F", "force", force, fmask & axis_available[..., None]),
                                              ("I", "image", image, imask), ("T", "text", text, tmask))):
            fb, fbk = getattr(self, f"fallback_{k}"), getattr(self, f"fallback_known_{k}")
            have = ref["mask"][k]
            rel_mask = mk & (have | fbk)  # (*lead, *token grid)
            on = rel_mask.flatten(len(lead)).any(-1)  # events carrying this modality (others: no tokens)
            tokens, tmask_abs = out[kind]
            rel_all = tokens.new_zeros((*lead, math.prod(rel_mask.shape[len(lead):]), 64))
            if on.any():  # compute only where the modality is present (padded batches are mostly empty)
                r = torch.where(have[on][..., None], ref["x"][k][on], fb)
                rel = self._relative(kind, x[on], mk[on], r, have[on] | fbk)
                tag = self.rel_kind.weight[m] + self.rel_status(status[..., m][on])  # (events, 64)
                if kind == "force":  # (events, 3 axes, 4 bins, 64) -> (events, 12, 64)
                    rel = rel + tag[:, None, None, :] + self.axis.weight[:, None] + self.bin.weight
                    rel = rel.flatten(1, 2)
                else:  # (events, tokens, 64)
                    rel = rel + tag[:, None, :]
                    if kind == "image":
                        rel = rel + self.spatial.weight
                rel_all[on] = rel.masked_fill(~rel_mask[on].flatten(1)[..., None], 0.0)
            out[kind] = (torch.cat((tokens, rel_all), -2), torch.cat((tmask_abs, rel_mask.flatten(len(lead))), -1))
        return out


class RefFusion(Fusion):
    """Fusion whose adapters also see each tool's causal early-life reference (arm A1r)."""

    def __init__(self, arm):
        super().__init__(arm)
        self.adapters = RefAdapters()

    def set_fallback(self, fb):
        self.adapters.set_fallback(fb)

    def forward(self, b, conditions=None, stream=None):
        if stream is not None:
            raise NotImplementedError("A1r is evaluated on whole packed views, not streamed")
        if "ref" not in b:
            raise RuntimeError("A1r needs embedding references: pack with wp09.reference.pack_ref")
        self.adapters._ref = b["ref"]
        try:
            return super().forward(b, conditions)
        finally:
            self.adapters._ref = None


def make_fusion(arm, options, carry=False):
    """carry: IT-002 fusion_carry_forward switch (False = registered fusion; see wp05.fusion.Fusion.carry).
    IT-004 options: independent_text (F1 on force+text), carry_decay (age-decayed carried embeddings)."""
    fusion = RefFusion(arm) if options.get("embedding_reference") else Fusion(arm)
    fusion.carry = bool(carry)
    fusion.independent_text = bool(options.get("independent_text", False))
    fusion.carry_decay = bool(options.get("carry_decay", False))
    if fusion.carry_decay:  # only this arm gets the extra parameter (registered checkpoints keep their keys)
        fusion.decay_log_tau = torch.nn.Parameter(torch.tensor(math.log(1740.0)))
    return fusion


def pack_for(fusion):
    """The packing function a fusion module needs (references only for A1r)."""
    return pack_ref if isinstance(fusion, RefFusion) else pack
