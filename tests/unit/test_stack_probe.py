"""RCA IT-025: stacking probe (neural forecast blended with a ridge fitted on the fit tools only)."""
import json
import types
import unittest
from unittest import mock

import numpy as np

from wp09 import stack_probe


def synthetic(seed=0):
    g = np.random.default_rng(seed)
    tools = [f"T{i}" for i in range(1, 7)]
    series, y, x = {}, {}, {}
    for u in tools:
        n = 8
        ids = [f"{u}R1B{j}/end" for j in range(n)]
        series[u] = types.SimpleNamespace(ids=ids)
        x[u] = g.normal(size=(n, 3))
        life = g.uniform(1500, 4000)
        for j, e in enumerate(ids):
            y[e] = float(max(0.0, life - 300 * j + 50 * x[u][j, 0]))
    fits = []
    for k in range(3):
        query = tools[2 * k: 2 * k + 2]
        fit = [u for u in tools if u not in query]
        fits.append(dict(fold=0, role=f"inner{k}", fit_scope=fit, query_scope=query,
                         predictions={u: dict(events=series[u].ids,
                                              mean=[y[e] + 400 for e in series[u].ids],
                                              median=[y[e] - 100 for e in series[u].ids]) for u in query}))
    ref = dict(run="R", arch="A", dataset="d", fits=fits)
    return ref, y, series, x


class StackProbe(unittest.TestCase):
    def setUp(self):
        self.ref, self.y, self.series, self.x = synthetic()
        feats = lambda s: {"R": (self.x[s.ids[0].split("R1")[0]], np.empty((len(s.ids), 0)))}  # noqa: E731
        self.patch = mock.patch.object(stack_probe, "features", feats)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def test_weight_one_is_the_model_alone(self):
        out = stack_probe.probe(self.ref, self.y, self.series)
        for pen in stack_probe.PENALTIES:
            self.assertAlmostEqual(out[f"mean|p{pen}|w1.0"]["mae_s"], 400.0, places=6)
            self.assertAlmostEqual(out[f"median|p{pen}|w1.0"]["mae_s"], 100.0, places=6)
        self.assertIn(stack_probe.DECISION_WEIGHT, stack_probe.WEIGHTS)

    def test_ridge_never_sees_query_tool_labels(self):
        # shifting one query tool's labels by 1e5 s must leave the ridge forecast of the other query tool of the same
        # inner fit unchanged: query-tool labels never enter that fit's ridge
        base = stack_probe.probe(self.ref, self.y, self.series)
        ref = json.loads(json.dumps(self.ref))
        u0 = ref["fits"][0]["query_scope"][0]
        shifted = dict(self.y)
        for e in self.series[u0].ids:
            shifted[e] = self.y[e] + 1e5
        ridge_only = stack_probe.probe(ref, shifted, self.series)["mean|p0.1|w0.0"]["per_tool_s"]
        # the other query tool of the same inner fit is unaffected: u0's labels never entered any ridge fit there
        other = ref["fits"][0]["query_scope"][1]
        fits_with_u0_in_fit = [f for f in ref["fits"] if u0 in f["fit_scope"]]
        self.assertTrue(fits_with_u0_in_fit)  # u0 is a fit tool elsewhere, so this is a real check of the scope
        self.assertAlmostEqual(ridge_only[other], base["mean|p0.1|w0.0"]["per_tool_s"][other], places=6)

    def test_blend_arithmetic(self):
        np.testing.assert_allclose(stack_probe.blend([10.0, 20.0], [0.0, 40.0], 0.5), [5.0, 30.0])
        np.testing.assert_allclose(stack_probe.blend([10.0], [0.0], 1.0), [10.0])

    def test_reference_extracts_carry_no_labels(self):
        self.assertTrue(stack_probe.REFERENCES)
        for p in stack_probe.REFERENCES:
            ref = json.loads(p.read_text())
            for f in ref["fits"]:
                self.assertFalse(set(f["fit_scope"]) & set(f["query_scope"]))
                for q in f["predictions"].values():
                    self.assertEqual(set(q), {"events", "mean", "median"})


if __name__ == "__main__":
    unittest.main()
