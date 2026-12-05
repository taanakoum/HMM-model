import itertools
import math
import unittest
from dataclasses import replace

import numpy as np
import torch
from scipy.integrate import quad
from scipy.linalg import expm

from wp03.core import (
    endpoint_likelihood,
    filter_sequence,
    interval_with_observations,
    log_kernel,
    lse,
    safe_log,
    smooth,
    tail_factor,
)
from wp03.model import CoreConfig, FactorialHMM
from wp03.passage import first_passage, scheduled_forecast
from wp03.pilot import packets


def d(x):
    return torch.as_tensor(x, dtype=torch.float64)


def chain(a, b):
    z = a * 0
    return torch.stack(
        (torch.stack((-a, a, z)), torch.stack((z, -b, b)), torch.stack((z, z, z)))
    )


class HMMChecks(unittest.TestCase):
    def test_log_series_keeps_diagonal_gradient(self):
        rate = d(1.0).requires_grad_()
        q = torch.zeros(5, 5, dtype=torch.double)
        q[0, 0], q[0, 1], q[0, 4] = -rate, 1e-100, rate - 1e-100
        v = log_kernel(q, 50.0)[0, 0]
        self.assertAlmostEqual(v.item(), -0.5)
        self.assertAlmostEqual(torch.autograd.grad(v, rate)[0].item(), -0.5)

    def test_rare_multijump_density_and_mass(self):
        q = torch.zeros(5, 5, dtype=torch.double)
        for i in range(4):
            q[i, i], q[i, i + 1] = -1.0, 1.0
        # Poisson probability of three jumps times hazard and the four-jump CDF.
        # Over this range the first omitted relative correction to the CDF
        # asymptotic is <=1e-10. Include a case below the float64 probability range.
        for seconds in (1e-8, 1e-100):
            x = seconds / 100
            exact = 3 * math.log(x) - math.lgamma(4) - x - math.log(100)
            mass = 4 * math.log(x) - math.lgamma(5)
            for kind, expected in (("exact", exact), ("interval", mass)):

                def evaluate(dt):
                    kwargs = (
                        {"gap_s": dt}
                        if kind == "exact"
                        else {"lower_s": 0.0, "upper_s": dt}
                    )
                    return tail_factor(q, kind, **kwargs)[..., 0]

                self.assertAlmostEqual(float(evaluate(seconds)), expected, places=9)
                mixed = evaluate(d([0.0, seconds, 120.0]))
                self.assertTrue(torch.isneginf(mixed[0]))
                self.assertAlmostEqual(float(mixed[1]), expected, places=9)

    def test_reversible_load_changes_at_fixed_degradation(self):
        # Two reversible operating states per stage. No physical degradation occurs.
        q = d(
            [
                [-1, 1, 0, 0, 0],
                [1, -1, 0, 0, 0],
                [0, 0, -1, 1, 0],
                [0, 0, 1, -1, 0],
                [0, 0, 0, 0, 0],
            ]
        )
        half = log_kernel(q, 50).exp()
        torch.testing.assert_close(half @ half, log_kernel(q, 100).exp())
        weights = d([[100, 1, 100, 1], [1, 100, 1, 100], [100, 1, 100, 1]])
        out = filter_sequence(
            d([[0.5, 0.5, 0, 0]]),
            q.expand(1, 3, 5, 5),
            d([[0, 100, 100]]),
            weights.log()[None],
            torch.ones(1, 3, dtype=torch.bool),
        )
        posterior = out.log_gamma[0].exp()
        self.assertTrue((posterior[[0, 1, 2], [0, 1, 0]] > 0.98).all())
        self.assertTrue((posterior[:, 2:] == 0).all())

    def test_rare_reachable_trap_precludes_finite_mean(self):
        before = d([[-1000, 0, 1000], [0, -1, 1], [0, 0, 0]])
        after = d([[0, 0, 0], [0, -1, 1], [0, 0, 0]])
        forecast = scheduled_forecast(d([0.5, 0.5]), [(before, 100)], after)
        self.assertIsNone(forecast.mean_s)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_enumerated_filtered_smoothed_and_endpoint_paths(self):
        q = chain(d(0.6), d(1.2))
        pi = d([[0.7, 0.3]])
        dt = d([[30.0, 80.0, 45.0]])
        weights = np.array([[0.3, 1.5], [1.6, 0.7], [1.1, 0.2]])
        out = filter_sequence(
            pi,
            q.expand(1, 3, 3, 3),
            dt,
            d(weights).log()[None],
            torch.ones((1, 3), dtype=torch.bool),
        )
        matrices = [expm(q.numpy()[:2, :2] * t / 100) for t in dt.numpy()[0]]
        end = expm(q.numpy()[:2, :2] * 0.75) @ np.array([0, 0.012])
        for count in (1, 2, 3):
            m = np.zeros(2)
            for path in itertools.product(range(2), repeat=count + 1):
                prob = pi[0, path[0]].item()
                for i in range(count):
                    prob *= matrices[i][path[i], path[i + 1]] * weights[i, path[i + 1]]
                m[path[-1]] += prob
            np.testing.assert_allclose(
                out.log_gamma[0, count - 1].exp(), m / m.sum(), rtol=1e-11
            )
            self.assertAlmostEqual(
                out.log_c[0, :count].sum().item(), math.log(m.sum()), places=11
            )
        for use_tail in (False, True):
            marg = np.zeros((3, 2))
            for path in itertools.product(range(2), repeat=4):
                v = float(pi[0, path[0]]) * (end[path[-1]] if use_tail else 1.0)
                for i in range(3):
                    v *= matrices[i][path[i], path[i + 1]] * weights[i, path[i + 1]]
                for i in range(3):
                    marg[i, path[i + 1]] += v
            factor = tail_factor(q, "exact", gap_s=75)[None] if use_tail else None
            np.testing.assert_allclose(
                smooth(out, factor)[0].exp(), marg / marg.sum(1)[:, None], rtol=1e-11
            )
            if use_tail:
                self.assertAlmostEqual(
                    float(endpoint_likelihood(out, q, "exact", gap_s=75)),
                    math.log(marg[0].sum()),
                    places=12,
                )

    def test_endpoint_units_censoring_stiffness_and_limits(self):
        a = d(2.0).requires_grad_()
        z = a * 0
        q = torch.stack((torch.stack((-a, a)), torch.stack((z, z))))
        for sec in [0.0, 30.0, 100000.0]:
            density = tail_factor(q, "exact", gap_s=sec)[0]
            self.assertAlmostEqual(
                density.item(), math.log(0.02) - sec * 0.02, places=8
            )
            self.assertAlmostEqual(
                tail_factor(q, "right_censored", gap_s=sec)[0].item(),
                -sec * 0.02,
                places=8,
            )
        density.backward()
        self.assertAlmostEqual(a.grad.item(), 0.5 - 1000.0, places=7)
        for lo, hi in ((20.0, 50.0), (100000.0, 100000.0001)):
            expected = -lo * 0.02 + math.log(-math.expm1(-0.02 * (hi - lo)))
            self.assertAlmostEqual(
                tail_factor(q, "bin", lower_s=lo, upper_s=hi).item(), expected, places=7
            )
        self.assertTrue(
            torch.isneginf(tail_factor(q, "interval", lower_s=20, upper_s=20)).all()
        )
        with self.assertRaises(ValueError):
            tail_factor(q, "interval", lower_s=51, upper_s=50)

    def test_interval_evidence_and_padding(self):
        q = d([[-2.0, 2.0], [0, 0]])
        valid = torch.tensor([[True, False], [False, False]])
        qs = q.expand(2, 2, 2, 2).clone()
        qs[~valid] = torch.nan
        dt = d([[40.0, math.nan], [math.nan, math.nan]])
        logb = d([[[math.log(0.3)], [math.nan]], [[math.nan], [math.nan]]])
        pi = d([[1.0], [1.0]])
        out = filter_sequence(pi, qs, dt, logb, valid)
        self.assertEqual(out.log_likelihood[1].item(), 0.0)
        self.assertTrue((out.log_c[~valid] == 0).all())
        v = interval_with_observations(pi, qs, dt, logb, valid, q, 20.0, 70.0).exp()
        np.testing.assert_allclose(
            v,
            [0.3 * (math.exp(-0.8) - math.exp(-1.4)), math.exp(-0.4) - math.exp(-1.4)],
        )
        impossible = interval_with_observations(pi, qs, dt, logb, valid, q, 5.0, 30.0)
        self.assertTrue(torch.isneginf(impossible[0]))
        invalid = torch.tensor([[False, True], [False, False]])
        with self.assertRaises(ValueError):
            filter_sequence(pi, qs, dt, logb, invalid)

    def test_gradcheck_rates_emissions_filter_and_mean(self):
        def f(parameters):
            a, b, mean = parameters
            q = chain(a.exp(), b.exp())
            # Independent scalar normal likelihood includes a learnable emission mean.
            obs = -0.5 * (d([0.8, -0.3]) - mean) ** 2 - 0.5 * math.log(2 * math.pi)
            out = filter_sequence(
                d([[1.0, 0.0]]),
                q.expand(1, 2, 3, 3),
                d([[0, 40]]),
                obs.expand(1, 2, 2),
                torch.ones((1, 2), dtype=torch.bool),
            )
            end = endpoint_likelihood(out, q, "exact", gap_s=20)
            prognosis = first_passage(out.final.exp()[0], q, 35)
            return torch.cat((end, prognosis.mean_s.reshape(1) / 100))

        self.assertTrue(
            torch.autograd.gradcheck(f, (d([0.1, -0.2, 0.3]).requires_grad_(),))
        )
        x = d([-math.inf, -math.inf]).requires_grad_()
        lse(x, 0).backward()
        np.testing.assert_array_equal(x.grad, [0, 0])
        self.assertTrue(torch.isneginf(safe_log(torch.zeros(1))).all())

    def test_first_passage_erlang_schedule_and_unresolved_mass(self):
        q = chain(d(2.0), d(2.0))
        pi = d([1.0, 0.0])
        forecast = first_passage(pi, q, 100.0)
        self.assertAlmostEqual(forecast.mean_s.item(), 100.0)
        self.assertAlmostEqual(forecast.survival.item(), 3 * math.exp(-2))
        self.assertAlmostEqual(forecast.failure.item(), 1 - 3 * math.exp(-2))
        self.assertAlmostEqual(forecast.density_per_s.item(), 0.04 * math.exp(-2))
        self.assertAlmostEqual(
            forecast.restricted_mean_s.item(),
            quad(lambda h: math.exp(-0.02 * h) * (1 + 0.02 * h), 0, 100)[0],
        )
        other = chain(d(1.0), d(3.0))
        scheduled = scheduled_forecast(pi, [(q, 30.0), (other, 60.0)], other)
        A = q.numpy()[:2, :2]
        B = other.numpy()[:2, :2]
        p = pi.numpy() @ expm(0.3 * A)
        end = p @ expm(0.6 * B)
        self.assertAlmostEqual(scheduled.survival.item(), end.sum())
        ref = (
            quad(lambda h: (pi.numpy() @ expm(A * h / 100)).sum(), 0, 30)[0]
            + quad(lambda h: (p @ expm(B * h / 100)).sum(), 0, 60)[0]
        )
        self.assertAlmostEqual(
            scheduled.mean_s.item(), ref + 100 * end @ np.linalg.solve(-B, np.ones(2))
        )
        trap = d([[-2, 1, 1], [0, 0, 0], [0, 0, 0]])
        unresolved = first_passage(pi, trap, 75)
        self.assertIsNone(unresolved.mean_s)
        self.assertAlmostEqual(unresolved.unresolved_tail_mass.item(), 0.5)
        self.assertAlmostEqual(
            unresolved.restricted_mean_s.item(), 37.5 + 25 * (-math.expm1(-1.5))
        )

    def test_registered_grids_masked_payloads_and_no_self_conditioning(self):
        for o in (1, 3):
            cfg = CoreConfig(regimes=o)
            model = FactorialHMM(cfg, 400.0)
            self.assertEqual(cfg.emission_input, 184)
            c = torch.zeros((1, 3, 16), dtype=torch.double)
            q = model.generator(c)
            self.assertEqual(q.shape, (1, 3, 4 * o + 1, 4 * o + 1))
            m = q[0, 0].detach().numpy()
            for i, j in zip(*np.where(m > 0)):
                self.assertTrue(
                    (i // o == j // o and j != 4 * o)
                    or j == (i + o if i // o < 3 else 4 * o)
                )
            np.testing.assert_allclose(m.sum(1), 0, atol=1e-14)
            np.testing.assert_allclose(expm(m).sum(1), 1)
            np.testing.assert_allclose(
                log_kernel(q[0, 0], 0).exp().detach(), np.eye(len(m))
            )
            v = torch.tensor([[True, True, False]])
            z = torch.zeros(1, 3, 16, dtype=torch.double, requires_grad=True)
            p = packets(z, v)
            fresh = p.fresh.clone()
            fresh[:, 1:] = False
            p = replace(
                p,
                fresh=fresh,
                conditions=c,
                history=z.new_zeros((1, 3, 32)),
                status=z.new_zeros((1, 3, 64)),
                quality=torch.full_like(p.quality, float("nan")),
                ages_s=torch.where(p.age_known, 0.0, torch.nan),
            )
            out, dg, og, reg = model(z, p, c, d([[15, 0, float("nan")]]), v)
            self.assertEqual(dg.shape[-1], 4)
            self.assertEqual(og.shape[-1], o)
            torch.testing.assert_close(
                out.log_gamma[:, 0], out.log_gamma[:, 1], rtol=0, atol=0
            )
            self.assertEqual(out.log_c[0, 1].item(), 0.0)
            self.assertTrue((out.log_b[:, 1:] == 0).all())
            out.log_likelihood.sum().backward()
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertTrue((z.grad[:, 1:] == 0).all())
            mu, _ = model.emission_parameters(p.context(v & p.fresh.any(-1)))
            self.assertIsNone(torch.autograd.grad(mu.sum(), z, allow_unused=True)[0])
