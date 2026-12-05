import unittest
from dataclasses import replace

import numpy as np
import torch
from scipy.stats import lognorm

from wp05.batch import pack
from wp05.pilot import cohort, source_reference
from wp05.replay import View, replay
from wp06.model import Integrated, objective, passage_summary, quantiles


class IntegratedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        data, ends = cohort(0, 3)
        cls.model = Integrated(
            np.mean(list(ends.values())), source_reference(data)
        ).eval()
        cls.views = [
            replay(events, View("feed"))[0][: i + 2]
            for i, events in enumerate(data.values())
        ]

    def test_moments_and_quantiles(self):
        with torch.no_grad():
            o = self.model.forward_sequence(pack(self.views, self.model.fallback))
        p, mu, sd = (o[k][0, 0].numpy() for k in ("gamma", "mu", "sd"))
        dist = lognorm(sd, scale=100 * np.exp(mu))
        for k, n in (("mean", 1), ("second_moment", 2)):
            self.assertAlmostEqual(o[k][0, 0].item(), p @ dist.moment(n), places=7)
        for v, prob in zip(
            quantiles(torch.tensor(np.log(p)), torch.tensor(mu), torch.tensor(sd)),
            (0.05, 0.5, 0.95),
        ):
            self.assertAlmostEqual(p @ dist.cdf(v.item()), prob, places=8)
        exp = passage_summary(
            torch.ones(1, dtype=torch.double),
            torch.tensor([[-2.0, 2.0], [0.0, 0.0]], dtype=torch.double),
        )
        np.testing.assert_allclose(
            exp["passage_quantiles_s"], -50 * np.log([0.95, 0.5, 0.05])
        )
        self.assertAlmostEqual(exp["horizon_risk"], 1 - np.exp(-2))

    def test_online_single_emission_and_order(self):
        m = self.model
        p = self.views[1]
        empty = replace(p[-1], event="extra", readings={}, ancestry={})
        points = p + [empty] if isinstance(p, list) else (*p, empty)
        conditions = torch.linspace(0, 1, len(p))[:, None].repeat(1, 16)
        c = torch.cat([conditions, conditions[-1:]])
        b = pack([points], m.fallback)
        b["c_event"] = c[None]
        with torch.no_grad():
            ref = m.forward_sequence(b)
        lengths = []
        hook = m.hmm.register_forward_pre_hook(
            lambda _, args: lengths.append(args[0].shape[1])
        )
        try:
            st = m.start_tool("first")
            for i, packet in enumerate(points):
                st, pred = m.step(st, "first", packet, c[i])
                for k in ("gamma", "mean", "passage_mean", "mu", "sd"):
                    torch.testing.assert_close(
                        pred[k], ref[k][0, i], rtol=1e-5, atol=0.001
                    )
                    if i == len(p):
                        torch.testing.assert_close(
                            pred[k], ref[k][0, i - 1], rtol=1e-5, atol=0.001
                        )
            self.assertEqual(lengths, [1] * len(points))
        finally:
            hook.remove()
        closed, zero = m.close_tool(st)
        self.assertEqual(zero, 0)
        with self.assertRaises(ValueError):
            m.step(closed, "first", p[0])
        with self.assertRaises(ValueError):
            m.step(st, "other", p[0])
        with torch.no_grad():
            a = m.forward_sequence(pack(self.views, m.fallback))
            b = m.forward_sequence(pack(self.views[::-1], m.fallback))
            for i, v in enumerate(self.views):
                for key in ("gamma", "mean", "passage_mean"):
                    torch.testing.assert_close(
                        a[key][i, : len(v)], b[key][-1 - i, : len(v)]
                    )

    def test_mixed_endpoint_and_censored_loss(self):
        m = self.model
        b = pack(self.views, m.fallback)
        o = m.forward_sequence(b)
        kinds = ["exact", "interval", "right_censored"]
        y = torch.full_like(b["times"], float("nan"))
        gaps = torch.tensor([1.0, 2.0, 3.0])
        args = dict(lower_s=gaps, upper_s=gaps + 1)
        loss, _ = objective(o, y, b["query"], gaps, "joint", kinds, **args)
        singles = []
        for i, kind in enumerate(kinds):
            bb = pack([self.views[i]], m.fallback)
            oo = m.forward_sequence(bb)
            _, x = objective(
                oo,
                y[i : i + 1, : len(self.views[i])],
                bb["query"],
                gaps[i],
                "joint",
                kind,
                lower_s=gaps[i],
                upper_s=gaps[i] + 1,
            )
            singles.append(x)
        torch.testing.assert_close(
            loss - 1e-4 * o["regularizer"],
            torch.stack(singles).mean(),
            atol=1e-5,
            rtol=1e-5,
        )
        self.assertTrue(
            torch.isfinite(torch.autograd.grad(loss, m.hmm.initial_logits)[0]).all()
        )

    def test_future_packet_cannot_change_earlier_gradients(self):
        model = self.model
        trajectory = self.views[-1]

        def prefix_stats(batch):
            out = model.forward_sequence(batch)
            value = out["mean"][0, 0] + out["passage_mean"][0, 0]
            grads = torch.autograd.grad(
                value, (model.hmm.initial_logits, model.heads[0].weight)
            )
            return (value.detach(), *grads)

        short = pack([trajectory[:1]], model.fallback)
        full = pack([trajectory], model.fallback)
        full["x"]["F"][:, 1:] += 100
        for ref, observed in zip(prefix_stats(short), prefix_stats(full)):
            torch.testing.assert_close(ref, observed, atol=0.001, rtol=1e-5)
        # Deliberately leak the perturbed future signal into the first query.
        broken = pack([trajectory[:1]], model.fallback)
        broken["x"]["F"][:, 0] = full["x"]["F"][:, -1]
        self.assertGreater(
            abs(float(prefix_stats(broken)[0] - prefix_stats(short)[0])), 0.001
        )
