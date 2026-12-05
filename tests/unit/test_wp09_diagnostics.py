"""Runtime assertions and the post-run health report (wp09.train.check_forecast, wp09.diagnose).

Every test states the requirement it verifies.
"""

import unittest

from wp09 import diagnose, train


def rec(**kw):
    r = dict(events=["a", "b", "c"], mean=[900.0, 600.0, 300.0], passage=[950.0, 650.0, 280.0],
             lo=[500.0, 300.0, 100.0], median=[850.0, 580.0, 290.0], hi=[1500.0, 1000.0, 600.0],
             gamma=[[0.5, 0.5], [0.2, 0.8], [0.0, 1.0]])
    r.update(kw)
    return r


class ForecastAssertions(unittest.TestCase):
    def test_valid_forecast_passes(self):
        train.check_forecast(rec(), "ok")
        train.check_forecast(rec(events=[], mean=[], passage=[], lo=[], median=[], hi=[], gamma=[]), "empty")

    def test_invalid_forecasts_fail_loudly(self):
        """Non-finite, non-positive, crossed quantiles, weights not summing to 1, or a length mismatch stop the fit."""
        bad = dict(nan=rec(mean=[900.0, float("nan"), 300.0]), negative=rec(lo=[500.0, -1.0, 100.0]),
                   crossed=rec(median=[850.0, 1200.0, 290.0]), weights=rec(gamma=[[0.5, 0.4], [0.2, 0.8], [0, 1]]),
                   length=rec(hi=[1500.0, 1000.0]))
        for name, r in bad.items():
            with self.subTest(name), self.assertRaises((ArithmeticError, AssertionError)):
                train.check_forecast(r, name)


class WarningKinds(unittest.TestCase):
    def test_warnings_of_one_kind_are_counted_together(self):
        """Counting ignores numbers and tool names, so 'the same problem in many fits' shows as one line."""
        a = diagnose.kind_of("hmm: best epoch is the 100-epoch ceiling (still improving: not converged)")
        b = diagnose.kind_of("hmm: best epoch is the 50-epoch ceiling (still improving: not converged)")
        c = diagnose.kind_of("forecast: tool T3 gets a nearly constant RUL forecast (sd/mean 0.010)")
        d = diagnose.kind_of("forecast: tool T7 gets a nearly constant RUL forecast (sd/mean 0.004)")
        self.assertEqual(a, b)
        self.assertEqual(c, d)
        self.assertNotEqual(a, c)


if __name__ == "__main__":
    unittest.main()
