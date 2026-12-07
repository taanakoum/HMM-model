"""RCA IT-026: stacked point forecast (neural expected value blended with the ridge control fitted on fit tools)."""
import inspect
import types
import unittest

import numpy as np

from wp02.data import Series
from wp02.probes import fit_probe
from wp09 import ensemble, reforecast, stack, train


def series(u, n=10, seed=0):
    g = np.random.default_rng(seed)
    ids = np.array([f"{u}R1B{j}/end" for j in range(n)])
    return Series(ids=ids, operation=np.arange(n), tau=np.cumsum(g.uniform(50, 150, n)),
                  absolute=g.normal(size=(n, 3, 8)), joint=g.normal(size=(n, 12)), image=np.zeros((n, 1)),
                  force_hash=np.array(["h"] * n), image_hash=np.array([""] * n), image_new_operation=np.zeros(n),
                  context=np.array([np.nan, np.nan, np.nan, 0.0, 0.0, 0.0]))


def labels_for(ss, seed=1):
    g = np.random.default_rng(seed)
    out = {}
    for u, s in ss.items():
        life = g.uniform(2000, 4000)
        for j, e in enumerate(s.ids):
            out[str(e)] = float(max(10.0, life - s.tau[j] + 30 * s.absolute[j, 0, 0]))
    return out


class Stack(unittest.TestCase):
    def setUp(self):
        self.ss = {f"T{i}": series(f"T{i}", seed=i) for i in range(1, 6)}
        self.y = labels_for(self.ss)
        self.fit = ["T1", "T2", "T3"]

    def test_weight_option(self):
        self.assertIsNone(stack.stack_weight({}))
        self.assertEqual(stack.stack_weight({"stack_ridge": 0.5}), 0.5)
        for bad in (-0.1, 1.5):
            with self.assertRaises(ValueError):
                stack.stack_weight({"stack_ridge": bad})

    def test_ridge_is_the_registered_control_when_force_is_visible(self):
        st = stack.RidgeStack.fit(self.ss, self.y, self.fit, 0.5)
        lab = {u: {e: self.y[str(e)] for e in self.ss[u].ids} for u in self.fit}
        ref = fit_probe({u: self.ss[u] for u in self.fit}, lab, "usage_abs", 0.1)
        s = self.ss["T4"]
        got = st.ridge(s, list(s.ids), [True] * len(s.ids))
        np.testing.assert_allclose(got, np.maximum(0, 100 * ref.predict(s)), rtol=1e-12)

    def test_only_fit_tool_labels_enter_the_ridge(self):
        a = stack.RidgeStack.fit(self.ss, self.y, self.fit, 0.5).params()
        y2 = dict(self.y)
        for u in ("T4", "T5"):  # labels of non-fit tools (monitor/validation/test) must not matter
            for e in self.ss[u].ids:
                y2[str(e)] = 1e7
        b = stack.RidgeStack.fit(self.ss, y2, self.fit, 0.5).params()
        np.testing.assert_equal(a, b)  # NaN-aware: the usage_abs fallback and unknown context are NaN by design
        self.assertEqual(a["units"], self.fit)
        # positive control: a fit tool's labels do change the ridge
        y3 = dict(self.y)
        for e in self.ss["T1"].ids:
            y3[str(e)] = self.y[str(e)] + 500.0
        c = stack.RidgeStack.fit(self.ss, y3, self.fit, 0.5).params()
        self.assertNotAlmostEqual(a["intercept"], c["intercept"], places=6)

    def test_ridge_input_is_causal_and_view_aware(self):
        st = stack.RidgeStack.fit(self.ss, self.y, self.fit, 0.5)
        s = self.ss["T4"]
        ev = list(s.ids)
        vis = [j % 3 != 0 for j in range(len(ev))]
        base = st.ridge(s, ev, vis)
        # hidden force readings: their values never matter
        s2 = Series(**{**s.__dict__, "absolute": s.absolute.copy(), "joint": s.joint.copy()})
        for j, v in enumerate(vis):
            if not v:
                s2.absolute[j] += 1e3
                s2.joint[j] -= 1e3
        np.testing.assert_array_equal(st.ridge(s2, ev, vis), base)
        # each event uses its own reading only: changing later readings leaves earlier forecasts unchanged
        s3 = Series(**{**s.__dict__, "absolute": s.absolute.copy()})
        s3.absolute[5:] += 50.0
        np.testing.assert_array_equal(st.ridge(s3, ev, vis)[:5], base[:5])
        # a hidden reading equals an unknown one (mean-imputed, known flag 0)
        s4 = Series(**{**s.__dict__, "absolute": s.absolute.copy(), "joint": s.joint.copy()})
        s4.absolute[~np.array(vis)] = np.nan
        s4.joint[~np.array(vis)] = np.nan
        np.testing.assert_allclose(st.ridge(s4, ev, [True] * len(ev)), base, rtol=1e-12)

    def test_params_round_trip_and_blend(self):
        st = stack.RidgeStack.fit(self.ss, self.y, self.fit, 0.5)
        back = stack.RidgeStack.from_params(st.params())
        s = self.ss["T5"]
        vis = [True] * len(s.ids)
        np.testing.assert_allclose(back.ridge(s, list(s.ids), vis), st.ridge(s, list(s.ids), vis), rtol=1e-12)
        np.testing.assert_allclose(st.point([100.0, 300.0], [300.0, 100.0]), [200.0, 200.0])
        neural = np.array([5.0, 6.0])
        point, r = stack.apply(None, s, list(s.ids[:2]), [True, True], neural)
        self.assertIsNone(r)
        np.testing.assert_array_equal(point, neural)
        tr = [types.SimpleNamespace(readings=("F", "T")), types.SimpleNamespace(readings=())]
        self.assertEqual(stack.force_visible(tr, [0, 1]), [True, False])

    def test_params_are_strict_json_and_round_trip(self):
        """RCA IT-028: every IT-027 fit crashed saving params with NaN (write_json uses allow_nan=False)."""
        import json

        st = stack.RidgeStack.fit(self.ss, self.y, self.fit, 0.5)
        self.assertTrue(np.isnan(np.asarray(st.probe.fallback, float)).any())  # the fixture really holds NaN
        text = json.dumps({"stack": st.params()}, allow_nan=False)  # raised ValueError before IT-028
        back = stack.RidgeStack.from_params(json.loads(text)["stack"])
        np.testing.assert_array_equal(np.isnan(back.probe.fallback), np.isnan(np.asarray(st.probe.fallback, float)))
        # RCA IT-029: every parameter array keeps its shape and values (NaN-aware) through the JSON round trip
        for got, want in ((back.probe.fallback, st.probe.fallback), (back.probe.coef, st.probe.coef),
                          (back.probe.scaler.mean, st.probe.scaler.mean),
                          (back.probe.scaler.scale, st.probe.scaler.scale),
                          (back.probe.scaler.supported, st.probe.scaler.supported)):
            self.assertEqual(np.shape(got), np.shape(want))
            np.testing.assert_array_equal(np.asarray(got, float), np.asarray(want, float))
        for u in ("T4", "T5"):
            s = self.ss[u]
            for vis in ([True] * len(s.ids), [j % 2 == 0 for j in range(len(s.ids))]):
                got = back.ridge(s, list(s.ids), vis)
                np.testing.assert_allclose(got, st.ridge(s, list(s.ids), vis), rtol=1e-12)
                self.assertTrue(np.isfinite(got).all())

    def test_every_forecast_path_applies_the_stack(self):
        src = inspect.getsource(train.fit_and_forecast)
        self.assertIn("RidgeStack.fit(s, labels, fit, w_stack)", src)  # fit tools only, after training
        self.assertIn("neural_mean=rec[\"mean\"]", src)
        self.assertIn("stack_apply(stack, series[u]", inspect.getsource(train.fit_diagnostics))
        self.assertIn("RidgeStack.from_params", inspect.getsource(reforecast.rebuild))
        self.assertIn("stack_apply(", inspect.getsource(reforecast.forecast))
        self.assertIn("stack_apply(", inspect.getsource(ensemble.ensemble))

    def test_architecture_and_registered_plan(self):
        from wp09 import jobs
        arm, regimes, options = train.arch_spec("F2w16s")
        self.assertEqual((arm, regimes, options["stack_ridge"], options["evidence_temper"]), ("F2", 1, 0.5, 0.0625))
        self.assertNotIn("F2w16s", train.P["architectures"])
        self.assertFalse(any(c[2] == "F2w16s" for c in jobs.configs()))
        for a in train.P["architectures"]:  # the registered architectures never stack
            self.assertIsNone(stack.stack_weight(train.arch_spec(a)[2]))


if __name__ == "__main__":
    unittest.main()
