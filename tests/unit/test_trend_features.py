"""RCA IT-005: causal force-trend features (wp09.trend): no future reading, no invisible reading, exact arithmetic."""
import unittest

import numpy as np

from wp09.trend import HALF_LIVES, NAMES, WINDOW, trend_features


def tool(n=12, seed=0):
    g = np.random.default_rng(seed)
    tau = np.cumsum(g.uniform(50, 150, n))
    absolute = g.normal(size=(n, 3, 8))
    visible = g.uniform(size=n) > 0.3
    visible[0] = False
    return tau, absolute, visible


class TrendFeatures(unittest.TestCase):
    def test_changing_any_future_reading_leaves_the_past_unchanged(self):
        tau, absolute, visible = tool()
        base = trend_features(tau, absolute, visible)
        for t in range(len(tau)):
            for mutate in ("value", "visibility", "drop"):
                a, v = absolute.copy(), visible.copy()
                if mutate == "value":
                    a[t + 1:] += 7.0
                elif mutate == "visibility":
                    v[t + 1:] = ~v[t + 1:]
                else:
                    a, v, tt = a[: t + 1], v[: t + 1], tau[: t + 1]
                out = trend_features(tau if mutate != "drop" else tt, a, v)
                np.testing.assert_array_equal(out[: t + 1], base[: t + 1])

    def test_invisible_readings_are_never_used(self):
        # an outage view hides readings: their values must not matter anywhere
        tau, absolute, visible = tool(seed=1)
        a = absolute.copy()
        a[~visible] = 1e6
        np.testing.assert_array_equal(trend_features(tau, a, visible), trend_features(tau, absolute, visible))

    def test_values_follow_their_definitions(self):
        n = 8
        tau = np.arange(1, n + 1) * 100.0
        absolute = np.zeros((n, 3, 8))
        absolute[:, :, 1] = (0.2 * np.arange(n))[:, None]  # log RMS rises 0.2 per reading = 0.2 per 100 s
        absolute[:, :, 3] = 1.0
        visible = np.ones(n, dtype=bool)
        f = dict(zip(NAMES, trend_features(tau, absolute, visible)[-1]))
        self.assertAlmostEqual(f["lrms_x_slope"], 0.2)
        self.assertAlmostEqual(f["lq95_y_slope"], 0.0)
        self.assertEqual(f["window_fill"], 1.0)
        self.assertAlmostEqual(f["window_span_100s"], WINDOW - 1)
        self.assertAlmostEqual(f["log1p_readings"], np.log1p(n))
        self.assertAlmostEqual(f["max_lrms_so_far"], 0.2 * (n - 1))
        a = 1 - 0.5 ** (1 / HALF_LIVES[1])
        e = 0.0
        for k in range(n):
            e = 0.2 * k if k == 0 else (1 - a) * e + a * 0.2 * k
        self.assertAlmostEqual(f["lrms_z_ewma5"], e)
        self.assertGreater(f["lrms_x_gap2_10"], 0)  # rising level: short average above long average
        self.assertEqual(f["short_window"], 0.0)

    def test_before_two_readings_the_trend_is_zero_and_flagged(self):
        tau = np.array([100.0, 200.0, 300.0])
        absolute = np.ones((3, 3, 8))
        out = dict(zip(NAMES, trend_features(tau, absolute, np.array([False, True, False]))[2]))
        self.assertEqual(out["short_window"], 1.0)
        self.assertEqual(out["lrms_x_slope"], 0.0)
        self.assertEqual(out["lrms_x_zchange"], 0.0)
        first = trend_features(tau, absolute, np.zeros(3, dtype=bool))
        self.assertTrue((first[:, :-1] == 0).all() and (first[:, -1] == 1).all())
        self.assertEqual(len(NAMES), 30)


if __name__ == "__main__":
    unittest.main()
