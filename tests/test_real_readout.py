import json
import unittest

import numpy as np
from scipy.stats import lognorm

from wp06.lifetime_readout import LifetimeReadout, calibrated_fit
from wp06.repair_development import DEST


class LifetimeTests(unittest.TestCase):
    def test_conditioned_distribution_in_seconds(self):
        model = LifetimeReadout(np.log(3200), 0, 0.55)
        d = lognorm(0.55, scale=3200)
        for t in (0, 50, 2500, 8000):
            mean, lo, hi = model.forecast(t, 300)
            self.assertAlmostEqual(
                float(mean), d.expect(lb=t, conditional=True) - t, places=5
            )
            for bound, p in ((lo, 0.05), (hi, 0.95)):
                self.assertAlmostEqual(float(d.sf(t + bound) / d.sf(t)), 1 - p)
                self.assertAlmostEqual(float(model.pit(t, 300, bound)), p)

    def test_calibration_group_exclusion(self):
        data = {
            k: np.array([[10.0, 300.0, y], [40.0, 300.0, y - 30]])
            for k, y in zip("abcd", (90, 170, 270, 550))
        }
        a = calibrated_fit(data, False)
        for row in a["calibration"]:
            self.assertEqual(set(row["fit"]), set(data) - {row["calibration"]})
        self.assertLess(a["levels"][0], a["levels"][1])
        self.assertEqual(a["parameters"]["slope"], 0)
