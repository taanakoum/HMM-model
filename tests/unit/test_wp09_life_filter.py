"""IT-005 learned recursive life filter (owner's options 1 + 2).

Checks: the gain starts at 0.3 and lies in (0, 1); a raw forecast consistent with one total life gives a filtered
RUL that falls exactly with the clock once the life estimate has converged; the filter is causal; padding events
carry the life estimate; the filtered forecast equals the shifted mixture mean in the model.
"""

import math
import unittest

import torch

from wp09.life_filter import LifeFilter


def inputs(raw, dt, states=4, desc=0):
    b, n = raw.shape
    var = (0.3 * raw) ** 2
    gamma = torch.full((b, n, states), 1.0 / states, dtype=torch.float64)
    fresh = torch.ones(b, n, 3, dtype=torch.bool)
    valid = torch.ones(b, n, dtype=torch.bool)
    d = torch.zeros(b, n, desc, dtype=torch.float64) if desc else None
    return raw, var, gamma, fresh, dt, valid, d


class LifeFilterTests(unittest.TestCase):
    def test_initial_gain_and_range(self):
        f = LifeFilter(4, 5, 3000.0)
        dt = torch.full((2, 6), 100.0, dtype=torch.float64)
        raw = torch.full((2, 6), 2000.0, dtype=torch.float64)
        _, g = f(*inputs(raw, dt, desc=5))
        torch.testing.assert_close(g, torch.full_like(g, 0.3))
        self.assertTrue(((g > 0) & (g < 1)).all())

    def test_consistent_life_gives_rul_falling_with_the_clock(self):
        f = LifeFilter(4, 0, 3000.0)
        dt = torch.full((1, 60), 50.0, dtype=torch.float64)
        tau = dt.cumsum(1)
        raw = 5000.0 - tau  # every raw forecast implies a total life of 5000 s
        filt, _ = f(*inputs(raw, dt))
        steps = torch.diff(filt[0, -10:])
        torch.testing.assert_close(steps, torch.full_like(steps, -50.0), atol=1e-3, rtol=0)  # falls with the clock
        self.assertLess(abs(float(filt[0, -1] + tau[0, -1]) - 5000.0), 1e-3)  # converged to the tool's own life
        self.assertLess(abs(float(filt[0, 0] + tau[0, 0]) - (3000 + 0.3 * 2000)), 1e-6)  # first step from the prior

    def test_causal_and_padding_carries_the_estimate(self):
        f = LifeFilter(4, 0, 3000.0)
        dt = torch.full((1, 20), 100.0, dtype=torch.float64)
        raw = 4000.0 - dt.cumsum(1)
        a, _ = f(*inputs(raw, dt))
        r2 = raw.clone()
        r2[:, 12:] += 900.0
        b, _ = f(*inputs(r2, dt))
        torch.testing.assert_close(a[:, :12], b[:, :12], rtol=0, atol=0)
        x = list(inputs(raw, dt))
        x[5] = x[5].clone()
        x[5][:, 7] = False  # padding event
        c, _ = f(*x)
        tau = dt.cumsum(1)
        self.assertAlmostEqual(float(c[0, 7] + tau[0, 7]), float(c[0, 6] + tau[0, 6]), places=9)

    def test_noisy_raw_forecasts_are_smoothed(self):
        torch.manual_seed(0)
        f = LifeFilter(4, 0, 4000.0)
        dt = torch.full((1, 50), 100.0, dtype=torch.float64)
        clean = 4000.0 - dt.cumsum(1)
        raw = (clean + 400 * torch.randn_like(clean)).clamp_min(10.0)
        filt, _ = f(*inputs(raw, dt))
        jitter = lambda x: float(torch.diff(x[0] + dt.cumsum(1)[0]).abs().mean())  # movement of implied life
        self.assertLess(jitter(filt), 0.5 * jitter(raw))
        self.assertTrue(math.isfinite(float(filt.sum())))


    def test_padded_batch_has_finite_gradients(self):
        """IT-006 regression: padding events (times 0 -> large negative dt, zero variance) must not send NaN back.

        IT-005 A1rwWF fits failed at the first expert step: log1p(dt/100) was NaN at padding, torch.where hid it in
        the forward but the backward multiplied the unselected branch's zero gradient by NaN.
        """
        torch.manual_seed(0)
        f = LifeFilter(4, 5, 3000.0)
        with torch.no_grad():
            f.gain[-1].weight.normal_()  # a trained gain: features matter
        times = torch.tensor([[100.0 * (i + 1) for i in range(10)],
                              [100.0 * (i + 1) for i in range(6)] + [0.0] * 4], dtype=torch.float64)
        dt = torch.diff(times, prepend=torch.zeros_like(times[:, :1]))
        valid = times > 0
        raw = torch.full((2, 10), 2500.0, dtype=torch.float64, requires_grad=True)
        var = torch.where(valid, (0.3 * raw.detach()) ** 2, torch.zeros(()).double()).requires_grad_()
        gamma = torch.full((2, 10, 4), 0.25, dtype=torch.float64)
        fresh = torch.ones(2, 10, 3, dtype=torch.bool)
        desc = torch.where(valid[..., None], torch.zeros(2, 10, 5).double(), torch.full((2, 10, 5), float("nan")).double())
        filt, g = f(raw, var, gamma, fresh, dt, valid, desc)
        self.assertTrue(bool(torch.isfinite(filt).all()) and bool(torch.isfinite(g).all()))
        self.assertTrue(bool((g[~valid] == 0).all()))
        (filt[valid].log().sum() + g[valid].sum()).backward()
        self.assertTrue(bool(torch.isfinite(raw.grad).all()))
        self.assertTrue(bool(raw.grad[valid].abs().sum() > 0))
        for name, prm in f.named_parameters():
            self.assertTrue(bool(torch.isfinite(prm.grad).all()), name)
        a, _ = f(raw.detach()[1:, :6], var.detach()[1:, :6], gamma[1:, :6], fresh[1:, :6], dt[1:, :6], valid[1:, :6],
                 desc[1:, :6])
        torch.testing.assert_close(filt.detach()[1:, :6], a, rtol=0, atol=1e-9)  # padding does not change the tool


if __name__ == "__main__":
    unittest.main()
