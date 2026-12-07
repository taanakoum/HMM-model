"""IT-003: inspection-informed first passage is causal, uses training tools only for its prior, and is correct
on known answers."""

import unittest

import numpy as np

from wp09 import inspection as I


def stream(n=12, dt=100.0, tool="X"):
    ev = []
    for i in range(1, n + 1):
        ev.append(dict(event_id=f"{tool}R{i}/end", kind="pass_end", tau_s=i * dt))
        ev.append(dict(event_id=f"{tool}R{i}/image", kind="inspection", tau_s=i * dt))
    return ev


def linear_readings(events, a=20.0, mu=30.0):  # wear = a + mu * tau / 1000
    return {e["event_id"]: a + mu * e["tau_s"] / 1000 for e in events if e["kind"] == "pass_end"}


class Inspection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.train = {}
        for j in range(6):
            t = np.arange(1, 30) * 100.0
            self.train[f"T{j}"] = (t, 20 + (25 + 5 * j) * t / 1000 + rng.normal(0, 2, len(t)))
        self.prior = I.fit_prior(self.train, horizon=1e5)

    def test_forecast_uses_only_readings_before_the_pass_end(self):
        ev = stream()
        rd = linear_readings(ev)
        a = I.forecast_tool(self.prior, ev, rd, 110.0, seed=1)
        for i in range(len(a)):
            changed = dict(rd)
            for e in ev:  # change the reading of pass i itself and of every later pass
                if e["kind"] == "pass_end" and e["tau_s"] >= a[i][1]:
                    changed[e["event_id"]] = 999.0
            b = I.forecast_tool(self.prior, ev, changed, 110.0, seed=1)
            self.assertEqual(a[i], b[i])

    def test_reading_is_released_by_its_inspection_not_its_pass_end(self):
        ev = stream()
        rd = linear_readings(ev)
        no_photo = [e for e in ev if e["event_id"] != "XR3/image"]  # pass 3 never inspected
        a = I.forecast_tool(self.prior, ev, rd, 110.0, seed=1)
        b = I.forecast_tool(self.prior, no_photo, rd, 110.0, seed=1)
        self.assertEqual(a[:3], b[:3])
        self.assertNotEqual(a[3], b[3])  # pass 3's reading was never released

    def test_first_pass_end_uses_the_population_prior_only(self):
        ev = stream()
        a = I.forecast_tool(self.prior, ev, linear_readings(ev), 110.0, seed=2)
        b = I.forecast_tool(self.prior, ev, {}, 110.0, seed=2)
        self.assertEqual(a[0], b[0])

    def test_known_answer_noise_free_linear_wear(self):
        p = I.Prior(c=1.0, m0=np.array([20.0, 30.0]), S0=np.diag([1e-8, 1e-8]), s_obs=1.0, sigma_b2=0.0, horizon=1e6)
        med, lo, hi = I.rul_quantiles(p, p.m0, p.S0, 1000.0, 110.0, np.random.default_rng(0))
        self.assertAlmostEqual(med, 2000.0, delta=1.0)  # 20 + 30 t/1000 = 110 at t = 3000 s
        self.assertLessEqual(lo, med)
        self.assertLessEqual(med, hi)

    def test_prior_is_learned_from_training_tools_only(self):
        p1 = I.fit_prior(self.train, horizon=1e5)
        p2 = I.fit_prior(dict(self.train), horizon=1e5)
        np.testing.assert_allclose(p1.m0, p2.m0)
        with self.assertRaises(ValueError):
            I.fit_prior({"only": self.train["T0"]}, horizon=1e5)  # one tool cannot define a population

    def test_metrics_split_by_life_third(self):
        rec = dict(y=[900.0, 600.0, 300.0], median=[800.0, 650.0, 250.0], tau_s=[100.0, 400.0, 700.0],
                   lo=[500.0, 500.0, 100.0], hi=[1200.0, 800.0, 400.0])
        m = I.tool_metrics(rec, life=1000.0)
        self.assertAlmostEqual(m["mae"], (100 + 50 + 50) / 3)
        self.assertEqual(m["elapsed_mae"], 0.0)
        self.assertEqual(m["coverage80"], 1.0)
        self.assertIsNotNone(m["early"])
        self.assertIsNotNone(m["late"])


if __name__ == "__main__":
    unittest.main()
