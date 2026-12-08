"""IT-001: configs/wp09.json `training_outages` switches the training outage curriculum (modality dropout).
Default true must reproduce wp05.replay.training_view exactly; false must give natural views only, with the same
sampler draws, so the ablation removes nothing but the outages."""

import unittest
from unittest import mock

from wp05.replay import training_view
from wp09 import train


class TrainingOutages(unittest.TestCase):
    CASES = [(s, "outer", "fit", e, f"T{t}") for s in (0, 1) for e in range(0, 30, 3) for t in range(1, 6)]

    def test_default_is_identical_to_training_view(self):
        with mock.patch.dict(train.P, {"training_outages": True}):
            for case in self.CASES:
                v, s = train.train_view(*case)
                w, r = training_view(*case)
                self.assertEqual(v, w)
                self.assertEqual(s.rng.random(), r.rng.random())

    def test_switch_off_gives_natural_views_with_the_same_draws(self):
        seen_outage = False
        with mock.patch.dict(train.P, {"training_outages": False}):
            for case in self.CASES:
                v, s = train.train_view(*case)
                w, r = training_view(*case)
                seen_outage |= w.mode != "natural"
                self.assertEqual((v.mode, v.subset), ("natural", "FIT"))
                self.assertEqual(v.policy, w.policy)
                self.assertEqual(s.rng.random(), r.rng.random())
        self.assertTrue(seen_outage, "the cases must include outage views for the test to mean anything")


if __name__ == "__main__":
    unittest.main()
