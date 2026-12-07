"""T1 multivariate PatchTST (VLT-HMM spec §10, §47.5) and the Temporal fusion mixin that plugs a trained temporal
encoder into the WP09 fusion (wp05.fusion.Fusion) in place of the frozen Mantis embeddings.

Interface contract: the encoder returns force features of shape (n, 3 axes, 4 chronological bins, 256) and a cell mask
(n, 3, 4), exactly the shape of the cached Mantis embeddings, so the force adapter, F0/F1, observation map, HMM and heads
are unchanged. The 60 causal force descriptors stay as before (temporal information; withdrawn with force).

Spec choices (documented interpretation, §10.1): window L = 8192 samples (8.192 s at the assumed 1000 Hz, as WP09),
patch P = 512 (0.512 s), stride S = 256, N_P = 31 patches per channel; hidden 128, 3 pre-norm Transformer blocks,
4 heads, channel-independent temporal attention, then one cross-channel attention layer per patch position (§10.5;
off in the A1t1nc ablation); valid-patch mean pooling into 4 chronological bins; LayerNorm and Linear 128 -> 256.
Channel normalization (§7.1) is fitted on the fit tools' valid samples only, tool-balanced, inside fit_scales.
Padding and missing axes never enter attention keys or pooling; fully masked rows give zeros, never NaN.
Training: the encoder is a submodule of the fusion, so it trains with the fusion in the fusion phase (lr of the
fusion) and follows the fusion's freezing afterwards. A separate Stage-1 temporal phase (§47.3) is a later experiment.
"""
import numpy as np
import torch
import torch.nn as nn

from . import windows

BINS = 4
OUT = 256
CHUNK = 16  # events per encoder call; fixed so results never depend on how many events a batch holds


def chunked(fn, *args, chunk=CHUNK):
    """Apply fn to rows of args in fixed-size chunks, zero-padding the last one (zero rows are empty windows / masked
    cells). Kernel shapes are then independent of the number of events, so an event's features are bitwise the same
    in a prefix and in the full stream (causality probe, RCA IT-017/IT-018)."""
    n = args[0].shape[0]
    outs, masks = [], []
    for i in range(0, n, chunk):
        parts = [a[i:i + chunk] for a in args]
        k = parts[0].shape[0]
        if k < chunk:
            parts = [torch.cat([p, p.new_zeros((chunk - k, *p.shape[1:]))]) for p in parts]
        f, m = fn(*parts)
        outs.append(f[:k])
        masks.append(m[:k])
    return torch.cat(outs), torch.cat(masks)


class PatchTST(nn.Module):
    def __init__(self, length=windows.LENGTH, patch=512, stride=256, width=128, depth=3, heads=4, cross=True,
                 channels=3, bins=BINS, out=OUT, dropout=0.1):
        super().__init__()
        if (length - patch) % stride:
            raise ValueError("length - patch must be a multiple of stride")
        self.length, self.patch, self.stride, self.channels, self.bins = length, patch, stride, channels, bins
        self.n_patch = (length - patch) // stride + 1
        self.embed = nn.Linear(patch, width)
        self.pos = nn.Parameter(torch.randn(self.n_patch, width) * 0.02)
        self.chan = nn.Parameter(torch.randn(channels, width) * 0.02)
        layer = lambda: nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, batch_first=True,  # noqa: E731
                                                   norm_first=True)
        self.temporal = nn.TransformerEncoder(layer(), depth, enable_nested_tensor=False)
        self.cross = layer() if cross else None
        self.norm = nn.LayerNorm(width)
        self.proj = nn.Linear(width, out)
        self.register_buffer("mean", torch.zeros(channels))
        self.register_buffer("sd", torch.ones(channels))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))
        self.register_buffer("bin_of", torch.div(torch.arange(self.n_patch) * bins, self.n_patch, rounding_mode="floor"))

    def sample_mask(self, length, axes):
        """(n, C, L) validity of samples: real (not front padding) and the axis present."""
        pos = torch.arange(self.length, device=length.device)
        real = pos[None, :] >= (self.length - length)[:, None]
        return real[:, None, :] & axes[:, :, None]

    @torch.no_grad()
    def fit_normalization(self, by_tool, units):
        """Tool-balanced per-channel mean/sd over valid samples of the given (fit) tools only.
        by_tool: {unit: (raw (n,C,L), length (n,), axes (n,C))}."""
        units = sorted(units)
        if set(units) != set(by_tool):
            raise ValueError("normalization input differs from the declared training units")
        means, second = [], []
        for u in units:
            raw, length, axes = by_tool[u]
            m = self.sample_mask(length.to(self.mean.device), axes.to(self.mean.device))
            x = raw.to(self.mean.device).double()
            n = m.sum((0, 2)).clamp(min=1)
            means.append((x * m).sum((0, 2)) / n)
            second.append((x * x * m).sum((0, 2)) / n)
        mu = torch.stack(means).mean(0)
        var = (torch.stack(second).mean(0) - mu ** 2).clamp(min=1e-12)
        self.mean.copy_(mu.float())
        self.sd.copy_(var.sqrt().float())
        self.fitted.fill_(True)

    def forward(self, raw, length, axes):
        """raw (n,C,L), length (n,), axes (n,C) bool -> features (n,C,bins,out), mask (n,C,bins)."""
        n, C, L = raw.shape
        if (C, L) != (self.channels, self.length):
            raise ValueError(f"expected (n, {self.channels}, {self.length}) windows, got {tuple(raw.shape)}")
        valid = self.sample_mask(length, axes)
        x = torch.where(valid, (raw.float() - self.mean[:, None]) / (self.sd[:, None] + 1e-6), 0.0)
        patches = x.unfold(-1, self.patch, self.stride)                       # (n,C,P,patch)
        pvalid = valid.unfold(-1, self.patch, self.stride).all(-1)            # (n,C,P)
        h = self.embed(patches) + self.pos + self.chan[None, :, None]         # (n,C,P,w)
        w = h.shape[-1]
        kpm = ~pvalid.reshape(n * C, self.n_patch)
        kpm = kpm & ~kpm.all(-1, keepdim=True)                                # fully masked rows: attend freely
        h = self.temporal(h.reshape(n * C, self.n_patch, w), src_key_padding_mask=kpm).reshape(n, C, self.n_patch, w)
        if self.cross is not None:
            hc = h.transpose(1, 2).reshape(n * self.n_patch, C, w)
            ckpm = ~pvalid.transpose(1, 2).reshape(n * self.n_patch, C)
            ckpm = ckpm & ~ckpm.all(-1, keepdim=True)
            hc = self.cross(hc, src_key_padding_mask=ckpm)
            h = hc.reshape(n, self.n_patch, C, w).transpose(1, 2)
        onehot = nn.functional.one_hot(self.bin_of, self.bins).to(h.dtype)    # (P,bins)
        weight = pvalid.to(h.dtype)[..., None] * onehot                       # (n,C,P,bins)
        count = weight.sum(2)                                                 # (n,C,bins)
        pooled = torch.einsum("ncpw,ncpb->ncbw", torch.nan_to_num(h), weight) / count.clamp(min=1)[..., None]
        mask = count > 0
        return self.proj(self.norm(pooled)) * mask[..., None], mask


class MantisCross(nn.Module):
    """T0x (§47.5): one cross-channel attention layer over the 3 axis embeddings of each Mantis time bin, residual,
    on the frozen cached Mantis features. The last projection starts at zero, so training starts from T0 exactly."""

    def __init__(self, width=OUT, heads=4, dropout=0.1):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, batch_first=True, norm_first=True)
        self.gate = nn.Linear(width, width)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x, mask):
        """x (n,3,bins,256), mask (n,3,bins) -> same shapes."""
        n, C, nb, w = x.shape
        t = x.transpose(1, 2).reshape(n * nb, C, w)
        kpm = ~mask.transpose(1, 2).reshape(n * nb, C)
        kpm = kpm & ~kpm.all(-1, keepdim=True)
        y = self.gate(self.layer(t, src_key_padding_mask=kpm)).reshape(n, nb, C, w).transpose(1, 2)
        return (x + y) * mask[..., None], mask


def build(options):
    kind = options.get("temporal")
    if kind == "patchtst":
        return PatchTST(cross=bool(options.get("cross_channel", True)))
    if kind == "mantis_cross":
        return MantisCross()
    raise ValueError(f"unknown temporal encoder {kind!r}")


def temporal_fusion(base, options):
    """A fusion class (subclass of `base`, e.g. wp05.fusion.Fusion) whose force input comes from a trained temporal
    encoder. State dicts carry the encoder, so wp09.reforecast.rebuild works through make_fusion(arm, options)."""
    kind = options.get("temporal")

    class Temporal(base):
        uses_raw_force = kind == "patchtst"

        def __init__(self, arm):
            super().__init__(arm)
            self.temporal = build(options)

        def force_inputs(self, b):
            x, m = b["x"]["F"], b["mask"]["F"]
            on = m.flatten(2).any(-1) & b["valid"]                           # events with fresh force
            if not on.any():
                return x, m
            if kind == "patchtst":
                f, fm = chunked(self.temporal, b["raw"][on], b["raw_len"][on], b["axes"][on])
            else:
                f, fm = chunked(self.temporal, x[on], m[on])
            fx = x.new_zeros(x.shape).index_put((on.nonzero(as_tuple=True)), f.to(x.dtype))
            fmask = torch.zeros_like(m).index_put((on.nonzero(as_tuple=True)), fm)
            return fx, fmask

        def forward(self, b, conditions=None, stream=None):
            fx, fm = self.force_inputs(b)
            b2 = dict(b, x={**b["x"], "F": fx}, mask={**b["mask"], "F": fm})
            return super().forward(b2, conditions, stream)

        def fit_scales(self, by_tool, units):
            super().fit_scales(by_tool, units)
            if kind == "patchtst":
                self.temporal.fit_normalization(
                    {u: (b["raw"][b["valid"]], b["raw_len"][b["valid"]], b["axes"][b["valid"]])
                     for u, b in by_tool.items()}, units)
                sc = self.adapters.scales["force"]  # encoder output is LayerNormed and trained: identity scaling
                sc.mean.zero_()
                sc.sd.fill_(1.0)
                sc.known.fill_(True)

    Temporal.__name__ = Temporal.__qualname__ = f"Temporal{base.__name__}"
    return Temporal


def pack_raw(pack, traces, fb, ds="nonastreda"):
    """wp05.batch.pack plus the raw causal force windows of every packet with a force reading:
    b["raw"] (B,N,3,L) float16, b["raw_len"] (B,N) long. Windows come from the reading key (wave hash)."""
    b = pack(traces, fb)
    B, N = b["valid"].shape
    raw = np.zeros((B, N, 3, windows.LENGTH), np.float16)
    length = np.zeros((B, N), np.int64)
    table = windows.store(ds)
    for i, tr in enumerate(traces):
        for j, p in enumerate(tr):
            r = p.readings.get("F")
            if r is not None:
                w, n = table[r.key]
                raw[i, j], length[i, j] = w, n
    b["raw"] = torch.from_numpy(raw)
    b["raw_len"] = torch.from_numpy(length)
    return b
