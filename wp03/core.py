"""Log-domain row-source CTMC transitions, filtering and retrospective smoothing."""

from dataclasses import dataclass
import math

import torch

TIME_SCALE = 100.0


def safe_log(p):
    if (p < 0).any() or not torch.isfinite(p).all():
        raise ValueError("Invalid probability or rate")
    positive = p > 0
    return torch.where(positive, torch.where(positive, p, 1.0).log(), -torch.inf)


def lse(x, dim):
    """A structural zero carries zero derivative, including all-unreachable slices."""
    possible = ~torch.isneginf(x).all(dim=dim, keepdim=True)
    total = torch.logsumexp(torch.where(possible, x, 0.0), dim=dim, keepdim=True)
    return torch.where(possible, total, -torch.inf).squeeze(dim)


def log_product(a, b):
    return lse(a.unsqueeze(-1) + b.unsqueeze(-3), -2)


def log_kernel(matrix, seconds):
    """Exponentiate a short Metzler step, then double in the log semiring."""
    matrix = matrix.double()
    seconds = torch.as_tensor(seconds, dtype=torch.float64, device=matrix.device)
    if (
        not torch.isfinite(seconds).all()
        or (seconds < 0).any()
        or not torch.isfinite(matrix).all()
    ):
        raise ValueError("Invalid matrix or elapsed cutting seconds")
    x = matrix * (seconds[..., None, None] / TIME_SCALE)
    # A one-state transient kernel has log(exp(T dt)) = T dt exactly.
    if x.shape[-2:] == (1, 1):
        if not torch.isfinite(x).all():
            raise OverflowError("Interval exceeds representable normalized exposure")
        return x
    stiffness = x.detach().abs().sum(-1).amax(-1)
    if not torch.isfinite(stiffness).all():
        raise OverflowError("Interval exceeds representable normalized exposure")
    # Uniformization shifts the series to nonnegative terms. Retaining at
    # least S-1 powers includes every shortest reachable path, even when an
    # adaptive matrix-norm approximation would discard the entire path.
    n = matrix.shape[-1]
    eye = torch.eye(n, dtype=matrix.dtype, device=matrix.device)
    doublings = torch.ceil(torch.log2(stiffness.clamp(min=0.5)) + 1).int()
    scale = torch.ldexp(seconds.expand_as(stiffness) / TIME_SCALE, -doublings)
    shift = (-matrix.detach().diagonal(dim1=-2, dim2=-1)).amax(-1).clamp_min(0)
    shifted = matrix + shift[..., None, None] * eye
    if (shifted < 0).any():
        raise ValueError("Expected a Metzler matrix")
    a = shifted * scale[..., None, None]
    # The scaled, shifted norm is <= 1. Past the first possible path,
    # 24 further factorial terms resolve the series at double precision.
    order = n + 24
    p = eye.expand_as(a)
    for j in range(order, 0, -1):
        p = eye + (a @ p) / j
    # Compute rare paths in log space when even an intermediate power could
    # underflow. Base this decision on the original rates and positive time.
    minimum = torch.where(shifted > 0, shifted.detach(), torch.inf).amin(dim=(-2, -1))
    t = seconds.expand_as(stiffness)
    log_scale = (
        torch.where(t > 0, t, 1.0).log()
        - math.log(TIME_SCALE)
        - doublings.double() * math.log(2.0)
    )
    tiny = (t > 0) & ((minimum.log() + log_scale) * (n - 1) < -600)
    log_p = safe_log(torch.where(tiny[..., None, None], eye, p))
    if tiny.any():
        # Give every diagonal in the log series positive slack. Otherwise a
        # zero shifted diagonal would discard its derivative through safe_log.
        extra = matrix.detach().abs().amax(dim=(-2, -1)).expand_as(t)[tiny]
        shifted_rare = shifted.expand_as(x)[tiny] + extra[..., None, None] * eye
        log_a = safe_log(shifted_rare) + log_scale[tiny][..., None, None]
        log_eye = safe_log(eye).expand_as(log_a)
        v = log_eye
        for j in range(order, 0, -1):
            # lse preserves zero gradients on structurally unreachable entries.
            v = lse(torch.stack((log_eye, log_product(log_a, v) - math.log(j))), 0)
        log_p = log_p.clone()
        log_p[tiny] = v - (extra * scale[tiny])[..., None, None]
    log_p = log_p - (shift * scale)[..., None, None]
    for bit in range(int(doublings.max())):
        log_p = torch.where(
            (doublings > bit)[..., None, None], log_product(log_p, log_p), log_p
        )
    return log_p


def check_generator(q):
    if q.dtype != torch.float64 or q.shape[-1] != q.shape[-2] or q.shape[-1] < 2:
        raise ValueError("Expected square float64 row-source generator")
    off = q - torch.diag_embed(q.diagonal(dim1=-2, dim2=-1))
    tol = 1e-12 * (1 + q.abs().sum(-1))
    if (
        not torch.isfinite(q).all()
        or (off < 0).any()
        or (q.sum(-1).abs() > tol).any()
        or (q[..., -1, :] != 0).any()
    ):
        raise ValueError("Invalid absorbing generator")


def check_prior(pi):
    if (
        pi.dtype != torch.float64
        or not torch.isfinite(pi).all()
        or (pi < 0).any()
        or (abs(pi.sum(-1) - 1) > 1e-10).any()
    ):
        raise ValueError("Expected a normalized float64 transient prior")


@dataclass(frozen=True)
class Filtered:
    log_gamma: torch.Tensor
    log_c: torch.Tensor
    final: torch.Tensor
    log_transition: torch.Tensor
    log_b: torch.Tensor
    valid: torch.Tensor

    @property
    def log_likelihood(self):
        return self.log_c.sum(-1)


def filter_sequence(pi, q, dt_s, log_b, valid, *, fresh=None):
    """Full sequences; padded intervals and emission payloads are never evaluated."""
    if pi.ndim != 2 or valid.ndim != 2 or valid.dtype != torch.bool:
        raise ValueError("Expected [B,S] prior and [B,N] boolean validity")
    b, s = pi.shape
    n = valid.shape[1]
    if (
        valid.shape != (b, n)
        or q.shape != (b, n, s + 1, s + 1)
        or dt_s.shape != (b, n)
        or log_b.shape != (b, n, s)
    ):
        raise ValueError("Inconsistent sequence shapes")
    if (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("Valid events must precede padding")
    if fresh is not None:
        if fresh.shape != valid.shape or fresh.dtype != torch.bool:
            raise ValueError("Invalid fresh evidence mask")
        if (log_b[valid & ~fresh] != 0).any():
            raise ValueError("Empty evidence must have unit emission")
    check_prior(pi)
    current = safe_log(pi)
    kernels = (
        safe_log(torch.eye(s, dtype=pi.dtype, device=pi.device))
        .expand(b, n, s, s)
        .clone()
    )
    emissions = torch.zeros_like(log_b, dtype=torch.float64)
    if valid.any():
        active = q[valid]
        check_generator(active)
        kernels[valid] = log_kernel(active[:, :s, :s], dt_s[valid])
        emission = log_b[valid].double()
        if torch.isnan(emission).any() or torch.isposinf(emission).any():
            raise ValueError("Invalid fresh log emission")
        emissions[valid] = emission
    steps = []
    scales = []
    for i in range(n):
        idx = valid[:, i]
        if fresh is not None:
            idx = idx & (fresh[:, i] | (dt_s[:, i] != 0))
        scale = pi.new_zeros(b)
        if idx.any():
            v = lse(current[idx, :, None] + kernels[idx, i], -2) + emissions[idx, i]
            c = lse(v, -1)
            if not torch.isfinite(c).all():
                raise ValueError("No posterior exists for an impossible observation")
            current = current.index_copy(0, idx.nonzero().flatten(), v - c[:, None])
            scale = scale.masked_scatter(idx, c)
        steps.append(current)
        scales.append(scale)
    return Filtered(
        torch.stack(steps, 1) if steps else pi[:, None, :][:, :0],
        torch.stack(scales, 1) if scales else pi[:, :0],
        current,
        kernels,
        emissions,
        valid,
    )


def smooth(filtered, log_tail=None):
    """Return retrospective log marginals. Padded outputs carry the final smoothed row."""
    beta = torch.zeros_like(filtered.final) if log_tail is None else log_tail
    if beta.shape != filtered.final.shape:
        raise ValueError("Endpoint factor shape differs from transient grid")
    out = []
    for i in reversed(range(filtered.valid.shape[1])):
        j = filtered.log_gamma[:, i] + beta
        norm = lse(j, -1)
        if not torch.isfinite(norm).all():
            raise ValueError("Impossible endpoint-conditioned smoother")
        out.append(j - norm[:, None])
        next_beta = (
            lse(
                filtered.log_transition[:, i]
                + (filtered.log_b[:, i] + beta)[:, None, :],
                -1,
            )
            - filtered.log_c[:, i, None]
        )
        beta = torch.where(filtered.valid[:, i, None], next_beta, beta)
    return torch.stack(out[::-1], 1) if out else filtered.log_gamma


def tail_factor(q, kind, *, gap_s=None, lower_s=None, upper_s=None):
    """Statewise exact density in seconds, interval mass or right-censor survival."""
    check_generator(q)
    t = q[..., :-1, :-1]
    if kind in {"interval", "bin"}:
        if gap_s is not None or lower_s is None or upper_s is None:
            raise ValueError("Interval requires both bounds and no point gap")
        lo = torch.as_tensor(lower_s, dtype=q.dtype, device=q.device)
        hi = torch.as_tensor(upper_s, dtype=q.dtype, device=q.device)
        if (hi < lo).any():
            raise ValueError("Reversed interval")
        # Integrated absorption from L through U avoids subtracting near-equal survival values.
        at_lower = log_kernel(t, lo)
        absorption = log_kernel(q, hi - lo)[..., :-1, -1]
        return lse(at_lower + absorption.unsqueeze(-2), -1)
    if gap_s is None or lower_s is not None or upper_s is not None:
        raise ValueError("Point or censor factor requires only gap_s")
    kernel = log_kernel(t, gap_s)
    if kind == "exact":
        return lse(kernel + safe_log(q[..., :-1, -1] / TIME_SCALE).unsqueeze(-2), -1)
    if kind == "right_censored":
        return lse(kernel, -1)
    raise ValueError("Unknown endpoint kind")


def endpoint_likelihood(filtered, q, kind, **gaps):
    factors = tail_factor(q, kind, **gaps)
    return filtered.log_likelihood + lse(filtered.final + factors, -1)


def interval_with_observations(pi, q, dt_s, log_b, valid, tail_q, lower_s, upper_s):
    """Bounds measured from time zero; each supplied observation establishes ongoing service."""
    lower = torch.as_tensor(lower_s, dtype=pi.dtype, device=pi.device)
    upper = torch.as_tensor(upper_s, dtype=pi.dtype, device=pi.device)
    if (
        not torch.isfinite(lower).all()
        or not torch.isfinite(upper).all()
        or (lower < 0).any()
        or (upper < lower).any()
    ):
        raise ValueError("Invalid endpoint interval")
    obs = filter_sequence(pi, q, dt_s, log_b, valid)
    elapsed = torch.where(valid, dt_s, 0.0).sum(-1)
    # Service beyond U makes the endpoint logically impossible.
    remaining_lower = (lower - elapsed).clamp_min(0)
    remaining_upper = (upper - elapsed).clamp_min(0)
    return endpoint_likelihood(
        obs, tail_q, "interval", lower_s=remaining_lower, upper_s=remaining_upper
    )
