"""IT-002 fused run: clock-consistency and late-overestimation terms of wp06.model.objective (extra_terms).

Default weights 0 give the registered objective exactly. The consistency term is zero for forecasts that move with
the RUL clock (constant error), grows with jitter, and only pairs consecutive labelled events of the same tool. The
late term is zero for underestimation and for events above late_s, positive for late overestimation. Gradients push
the forecast in the right direction. The full objective adds exactly extra_terms to the expert loss.
"""

import unittest

import torch

import wp06.model as model
from wp06.model import extra_terms


def series(errors, y):
    y = torch.tensor([y], dtype=torch.double)
    mean = y + torch.tensor([errors], dtype=torch.double)
    return mean, y, torch.ones_like(y, dtype=torch.bool)


class ExtraTerms(unittest.TestCase):
    def test_zero_weights_add_nothing(self):
        mean, y, keep = series([1.0, -2.0, 3.0], [9.0, 8.0, 7.0])
        self.assertEqual(float(extra_terms(mean, y, keep, 0.0, 0.0, 6.0)), 0.0)

    def test_clock_consistent_forecast_has_zero_consistency_cost(self):
        mean, y, keep = series([2.5, 2.5, 2.5, 2.5], [30.0, 29.0, 27.5, 26.0])  # constant bias, moves with the clock
        self.assertAlmostEqual(float(extra_terms(mean, y, keep, 1.0, 0.0, 6.0)), 0.0)

    def test_jitter_costs_more_than_smooth(self):
        smooth = extra_terms(*series([1.0, 1.2, 1.4, 1.6], [30.0, 29.0, 28.0, 27.0]), 1.0, 0.0, 6.0)
        jitter = extra_terms(*series([1.0, -3.0, 4.0, -2.0], [30.0, 29.0, 28.0, 27.0]), 1.0, 0.0, 6.0)
        self.assertGreater(float(jitter), float(smooth))
        self.assertGreater(float(smooth), 0.0)

    def test_pairs_skip_unlabelled_events_and_tools_do_not_mix(self):
        mean, y, keep = series([1.0, 50.0, 1.0], [30.0, 29.0, 28.0])
        keep[0, 1] = False  # the wild middle event is not labelled: pair (0, 2) has zero error change
        self.assertAlmostEqual(float(extra_terms(mean, y, keep, 1.0, 0.0, 6.0)), 0.0)
        two = torch.cat([series([5.0], [10.0])[0], series([-5.0], [10.0])[0]])
        ys = torch.tensor([[10.0], [10.0]], dtype=torch.double)
        self.assertAlmostEqual(float(extra_terms(two, ys, torch.ones_like(ys, dtype=torch.bool), 1.0, 0.0, 6.0)), 0.0)

    def test_late_term_is_asymmetric_and_late_only(self):
        under = extra_terms(*series([-3.0, -2.0], [5.0, 4.0]), 0.0, 1.0, 6.0)
        over = extra_terms(*series([3.0, 2.0], [5.0, 4.0]), 0.0, 1.0, 6.0)
        early_over = extra_terms(*series([3.0, 2.0], [30.0, 29.0]), 0.0, 1.0, 6.0)
        self.assertEqual(float(under), 0.0)
        self.assertEqual(float(early_over), 0.0)
        self.assertGreater(float(over), 0.0)

    def test_gradients_point_the_right_way(self):
        mean, y, keep = series([3.0, 3.0], [5.0, 4.0])
        mean.requires_grad_(True)
        extra_terms(mean, y, keep, 0.0, 1.0, 6.0).backward()
        self.assertTrue((mean.grad > 0).all())  # lowering the late overestimate lowers the loss
        mean2, y2, keep2 = series([0.0, 4.0], [5.0, 4.0])
        mean2.requires_grad_(True)
        extra_terms(mean2, y2, keep2, 1.0, 0.0, 6.0).backward()
        self.assertGreater(float(mean2.grad[0, 1]), 0.0)  # the jump up is pulled back down
        self.assertLess(float(mean2.grad[0, 0]), 0.0)

    def test_objective_adds_exactly_extra_terms(self):
        import numpy as np

        from wp05.batch import pack
        from wp05.pilot import cohort, source_reference
        from wp05.replay import View, replay

        torch.manual_seed(0)
        data, ends = cohort(0, 3)
        m = model.Integrated(np.mean(list(ends.values())), source_reference(data)).eval()
        views = [replay(events, View("feed"))[0][: i + 6] for i, events in enumerate(data.values())]
        b = pack(views, m.fallback)
        with torch.no_grad():
            o = m.forward_sequence(b)
        y = (o["mean"].detach() * 0.8 + 50.0).float()  # synthetic finite positive targets (s)
        gaps = torch.tensor([1.0, 2.0, 3.0])
        for phase in ("expert", "joint"):
            base = model.objective(o, y, b["query"], gaps, phase)[0]
            same = model.objective(o, y, b["query"], gaps, phase, consistency=0.0, late=0.0)[0]
            torch.testing.assert_close(base, same, rtol=0, atol=0)
            full = model.objective(o, y, b["query"], gaps, phase, consistency=0.2, late=0.3, late_s=600.0)[0]
            keep = b["query"] & o["filtered"].valid & y.isfinite() & (y > 0)
            yy = torch.where(keep, y / 100, 1.0).double()
            extra = extra_terms(o["mean"] / 100, yy, keep, 0.2, 0.3, 6.0)
            torch.testing.assert_close(full - base, extra)
        hmm = model.objective(o, y, b["query"], gaps, "hmm", consistency=0.2, late=0.3)[0]
        torch.testing.assert_close(hmm, model.objective(o, y, b["query"], gaps, "hmm")[0], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
