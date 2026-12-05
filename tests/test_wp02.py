import unittest
from dataclasses import replace

import numpy as np

from wp02.controls import toy
from wp02.features import fallback_reference, physical_features, replay
from wp02.probes import Scaler, episode, fit_probe, support_bias
from wp02.run import support_packet


class PhysicalTests(unittest.TestCase):
    def test_constant_short_mask_and_known_physical_units(self):
        t = np.arange(512) / 1000
        x = np.tile([2.0, 0.0, -1.0], (len(t), 1))
        a, j = physical_features(x, t, 1000)
        self.assertAlmostEqual(a[0, 0], np.arcsinh(2))
        self.assertAlmostEqual(a[0, 1], np.log(2 + 1e-6))
        self.assertAlmostEqual(a[0, 2], np.log(1e-6))
        self.assertAlmostEqual(a[0, 4], np.log1p(1e-8))
        self.assertTrue(np.isnan(a[0, 5:]).all())
        self.assertTrue(np.isnan(a[1, 4:]).all())
        self.assertTrue(np.isnan(j).all())
        self.assertTrue(np.isnan(physical_features(x[:31], t[:31], 1000)[0]).all())

    def test_known_tones_and_alias_negative_control(self):
        fs = 1000
        t = np.arange(2048) / fs
        x = np.column_stack([np.sin(2 * np.pi * f * t) for f in (31.25, 250, 375)])
        a, j = physical_features(x, t, fs)
        self.assertAlmostEqual(a[0, 1], np.log(np.sqrt(0.5) + 1e-6), places=8)
        np.testing.assert_allclose(j[9:], [0, 1, 1], atol=1e-10)
        # A bin-centered tone through the periodic Hann occupies three bins with these masses.
        mass = np.array([1 / 6, 2 / 3, 1 / 6])
        np.testing.assert_allclose(
            j[6:9], -sum(mass * np.log(mass)) / np.log(129), atol=1e-10
        )
        wrong = physical_features(x[::2], t[::2], 500)[1]
        self.assertLess(wrong[-1], 0.001)  # 375 Hz aliases to 125 Hz

    def test_do_not_bridge_gaps_or_read_masked_samples(self):
        t = np.arange(100) / 1000
        x = np.zeros((100, 3))
        x[50:] = 2
        t[50:] += 1
        a, j = physical_features(x, t, 1000)
        np.testing.assert_allclose(a[:, 7], np.log(1e-8))
        valid = np.ones(x.shape, bool)
        valid[:, 0] = False
        expect = physical_features(x, t, 1000, valid)
        x[:, 0] = 1e25
        for aa, bb in zip(expect, physical_features(x, t, 1000, valid)):
            np.testing.assert_equal(aa, bb)

    def test_first_four_prior_only_and_missing_field_modes(self):
        ops = np.arange(1, 8)
        a = np.full((7, 3, 8), np.nan)
        a[:, 0, 0] = [2, 4, 6, 8, 100, 101, 102]
        a[1, 0, 0] = np.nan
        a[4:, 0, 1] = 12
        f = np.full((3, 8), np.nan)
        f[0, 0] = 10
        f[0, 1] = 3
        j = np.full((7, 12), np.nan)
        v, m = replay(ops, a, j, f)
        self.assertEqual((v.shape, m.shape), ((7, 60), (7, 9)))
        self.assertEqual(v[0, 8], -8)
        self.assertTrue(np.isnan(v[1]).all())
        self.assertEqual(v[2, 8], 4)
        self.assertEqual(v[4, 8], 94)
        self.assertEqual(v[6, 8], 96)
        self.assertEqual(v[4, 9], 9)
        np.testing.assert_equal(m[4, :3], [0, 0, 1])
        self.assertEqual(v.shape[1] * 2 + m.shape[1], 129)
        a[5:] = 332
        np.testing.assert_equal(replay(ops, a, j, f)[0][:5], v[:5])


class ScopeTests(unittest.TestCase):
    def test_equal_tool_moments_and_fallback(self):
        sc = Scaler.fit([np.array([[1, np.nan]] * 7), np.array([[5, np.nan]])])
        np.testing.assert_equal(sc.mean, [3, 0])
        np.testing.assert_equal(sc.scale, [2, 1e-4])
        np.testing.assert_equal(
            sc.apply(np.array([[5, 999]]), np.zeros((1, 0))), [[1, 0, 1, 0]]
        )
        s, _ = toy("A", 0, 1, np.random.default_rng(1))
        a = np.full_like(s.absolute, np.nan)
        a[:4, 0, 0] = 1
        b = a.copy()
        b[:4] = np.nan
        b[0, 0, 0] = 5
        self.assertEqual(
            fallback_reference([replace(s, absolute=a), replace(s, absolute=b)])[0, 0],
            3.0,
        )

    def test_support_access_spy_and_nonmutation(self):
        class Guard(dict):
            def __getitem__(self, key):
                if key not in {"z/1", "z/2"}:
                    raise AssertionError("Forbidden query label access")
                return super().__getitem__(key)

        ids = ["z/1", "z/2"]
        labels = Guard({"z/1": 300, "z/2": 200, "z/13": 0})
        support = support_packet(ids, labels)
        original = {"z/1": 1.0, "z/2": 1.0}
        self.assertAlmostEqual(support_bias(ids, support, original, 1), 1.0)
        self.assertEqual(original, {"z/1": 1.0, "z/2": 1.0})
        with self.assertRaises(ValueError):
            support_bias(ids, dict(support, foreign=2), original, 1)
        s, y = toy("z", 0, 0.1, np.random.default_rng(0))
        source, ys = toy("s", 0, 0.1, np.random.default_rng(2))
        model = fit_probe({"s": source}, {"s": ys}, "usage_rel", 0.1)
        before = model.predict(s).copy()
        aa, _, bb = episode(s, list(y))
        p = before[aa]
        for shift in (0, 1000):
            support_bias(
                s.ids[aa],
                {e: y[e] + shift for e in s.ids[aa]},
                dict(zip(s.ids[aa], p)),
                1,
            )
        np.testing.assert_equal(model.predict(s), before)
        self.assertTrue((s.operation[bb] >= 13).all())
        np.testing.assert_allclose(
            y[s.ids[0]] + s.tau[0] - s.tau[bb], [y[e] for e in s.ids[bb]]
        )
        h = s.force_hash.copy()
        h[12] = h[0]
        with self.assertRaises(ValueError):
            episode(replace(s, force_hash=h), list(y))
        with self.assertRaises(ValueError):
            fit_probe({"s": source}, {"s": dict(ys, foreign=99)}, "image", 0.1)


if __name__ == "__main__":
    unittest.main()
