"""Idea 1 (equal-weight bag of the 5 fits) and idea 2 (A1r: causal early-life embedding references).

Every test states the requirement it verifies. Synthetic tools only; no real label is read.
"""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic_wp09 as sy  # noqa: E402

from wp05.replay import View, replay  # noqa: E402
from wp06.model import quantiles  # noqa: E402
from wp09 import ensemble, jobs, reference, score, train  # noqa: E402


def trace(view=View("physical"), n_pass=16, seed=0):
    _, _, _, _, events = sy.cohort(matwi_like=False, n_pass=n_pass)
    u = sorted(events)[seed]
    return replay(events[u], view)[0]


class Reference(unittest.TestCase):
    def test_reference_is_the_median_of_earlier_readings_of_the_first_four_operations(self):
        """Contract 17.2 rule on embeddings: for event t, the median over the tool's visible readings delivered at
        operations <= 4 and strictly before t; status partial while operation <= 4, frozen after."""
        tr = trace()
        r = reference.prefix_reference([tr])
        for m, k in enumerate("FIT"):
            pool = []
            for j, p in enumerate(tr):
                if pool:
                    want = np.median(np.stack(pool), 0)
                    np.testing.assert_allclose(r["x"][k][0, j], want, rtol=1e-6)
                    self.assertEqual(r["status"][0, j, m], 2 if p.op > reference.Q else 1)
                else:
                    self.assertEqual(r["status"][0, j, m], 0)
                    self.assertFalse(r["mask"][k][0, j].any())
                if k in p.readings and p.op <= reference.Q:
                    pool.append(np.asarray(p.readings[k].payload["x"], np.float32))
            self.assertTrue(pool, f"synthetic tool has no early {k} reading")

    def test_current_event_never_enters_its_own_reference(self):
        """The first event carrying each modality has no reference of its own yet (contract: never insert the
        current packet before computing its prefix-relative features)."""
        tr = trace()
        r = reference.prefix_reference([tr])
        for m, k in enumerate("FIT"):
            first = next(j for j, p in enumerate(tr) if k in p.readings)
            self.assertEqual(r["status"][0, first, m], 0)

    def test_reference_freezes_after_operation_four(self):
        """Readings after operation 4 never change the reference (no search far into the lifecycle)."""
        tr = trace()
        r = reference.prefix_reference([tr])
        late = [j for j, p in enumerate(tr) if p.op > reference.Q]
        for k in "FIT":
            for j in late[1:]:
                np.testing.assert_array_equal(r["x"][k][0, j], r["x"][k][0, late[0]])

    def test_hidden_modality_never_enters_the_reference(self):
        """Under an outage view that hides photos, no photo reference exists (it is rebuilt from the view)."""
        tr = trace(View("physical", "permanent", "FT"))
        r = reference.prefix_reference([tr])
        self.assertFalse(any("I" in p.readings for p in tr))
        self.assertFalse(r["mask"]["I"].any())
        self.assertTrue((r["status"][..., 1] == 0).all())

    def test_fallback_is_the_tool_balanced_median_of_fit_tools(self):
        """Fallback = median over tools of each tool's early-reference median (each tool counts once)."""
        _, _, _, _, events = sy.cohort(matwi_like=False, n_pass=16)
        trs = {u: replay(events[u], View("physical"))[0] for u in sorted(events)[:3]}
        fb = reference.fallback(trs)
        per = [np.median(np.stack([np.asarray(p.readings["I"].payload["x"]) for p in tr
                                   if "I" in p.readings and p.op <= reference.Q]), 0) for tr in trs.values()]
        np.testing.assert_allclose(fb["I"][0], np.median(np.stack(per), 0), rtol=1e-6)
        self.assertTrue(fb["I"][1].all())


def physical_fallback():
    from wp02.features import fallback_reference

    _, s, _, _, _ = sy.cohort(matwi_like=False, n_pass=16)
    return fallback_reference([s[u] for u in sorted(s)])


def fitted_fusion(tr):
    f = reference.RefFusion("F1")
    b = reference.pack_ref([tr], physical_fallback())
    with torch.no_grad():
        f.fit_scales({"u": b}, ["u"])
    return f, b


class RelativeTokens(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.tr = trace()
        self.f, self.b = fitted_fusion(self.tr)

    def adapted(self, b):
        a = self.f.adapters
        a._ref = b["ref"]
        try:
            x, m = b["x"], b["mask"]
            return a(x["F"], m["F"], x["I"], m["I"], x["T"], m["T"], b["physical"], b["physical"].isfinite(),
                     b["reference"], b["axes"])
        finally:
            a._ref = None

    def test_tool_constant_offset_cancels_exactly(self):
        """A constant shift of every photo embedding of the tool (lighting, camera pose) leaves every relative
        photo token that uses the tool's own reference unchanged: scale(x) - scale(r) = (x - r) / sd."""
        shifted = copy.deepcopy(self.tr)
        c = np.random.default_rng(1).normal(0, 3, 384).astype(np.float32)
        for p in shifted:
            if "I" in p.readings:
                p.readings["I"].payload["x"] = p.readings["I"].payload["x"] + c
        b2 = reference.pack_ref([shifted], physical_fallback())
        own = self.b["ref"]["status"][0, :, 1] > 0
        t1, m1 = self.adapted(self.b)["image"]
        t2, _ = self.adapted(b2)["image"]
        rel1, rel2 = t1[0, :, 9:], t2[0, :, 9:]
        self.assertTrue((m1[0, own, 9:]).any())
        torch.testing.assert_close(rel1[own], rel2[own], rtol=1e-5, atol=1e-5)
        self.assertFalse(torch.allclose(t1[0, own, :9], t2[0, own, :9]))  # absolute tokens do see the shift

    def test_relative_tokens_are_bounded_for_extreme_changes(self):
        """A new tool moving 1e6 training sd on a coordinate gives a bounded relative token (difference clipped at
        +-10 sd), so no single coordinate can swamp the attention pooling."""
        a = self.f.adapters
        sc = a.scales["image"]
        x = torch.zeros(1, 9, 384)
        r = torch.zeros(1, 9, 384)
        x[..., 0] = sc.mean[0] + 1e6 * sc.sd[0]
        r[..., 0] = sc.mean[0]
        m = torch.ones(1, 9, dtype=torch.bool)
        rel = a._relative("image", x, m, r, m)
        bound = reference.CLIP * a.proj["image"][0].weight[:, 0].abs()
        self.assertTrue((rel[0, 0].abs() <= bound + 1e-5).all())

    def test_relative_tokens_only_where_the_modality_is_present(self):
        """Events without a photo get no relative photo token (missing modality contributes nothing)."""
        _, m = self.adapted(self.b)["image"]
        has = self.b["mask"]["I"][0].any(-1)
        self.assertFalse(m[0, ~has].any())
        self.assertEqual(m.shape[-1], 18)
        self.assertEqual(self.adapted(self.b)["force"][1].shape[-1], 16 + 12)

    def test_relative_parameters_learn_and_reference_is_required(self):
        """The relative embeddings receive gradients through the fusion output; A1r refuses unreferenced batches."""
        b = dict(self.b)
        c = torch.zeros((1, len(self.tr), 16))
        out = self.f(b, c)
        out["direct"].sum().backward()
        self.assertGreater(float(self.f.adapters.rel_kind.weight.grad.abs().sum()), 0)
        self.assertGreater(float(self.f.adapters.proj["image"][0].weight.grad.abs().sum()), 0)
        b.pop("ref")
        with self.assertRaises(RuntimeError):
            self.f(b, c)

    def test_parameter_cost_is_two_small_embeddings(self):
        """A1r adds exactly 2 x 3 x 64 = 384 trainable parameters to the fusion module."""
        from wp05.fusion import Fusion

        n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
        self.assertEqual(n(reference.RefFusion("F1")) - n(Fusion("F1")), 384)


def member(rng, n=6, s=5):
    lg = torch.log_softmax(torch.tensor(rng.normal(0, 1, (n, s))), -1)
    mu = torch.tensor(rng.normal(2.5, 0.5, (n, s)))
    sd = torch.tensor(rng.uniform(0.1, 0.8, (n, s)))
    w = lg.exp()
    return dict(events=[f"e{i}" for i in range(n)], tau_s=list(range(n)), realized=["F"] * n, log_gamma=lg, mu=mu,
                sd=sd, mean=100 * (w * (mu + sd ** 2 / 2).exp()).sum(-1), passage_mean=torch.tensor(rng.uniform(1, 9, n)),
                ctmc=torch.tensor(rng.uniform(0, 1, n)), neural=torch.tensor(rng.uniform(0, 1, n)))


class Bag(unittest.TestCase):
    def test_one_member_bag_is_that_member(self):
        """A mixture of one fit reproduces that fit's mean, quantiles and distribution."""
        o = member(np.random.default_rng(0))
        rec = ensemble.mixture([o], full=True)
        q = quantiles(o["log_gamma"], o["mu"], o["sd"])
        np.testing.assert_allclose(rec["mean"], o["mean"].numpy(), rtol=1e-12)
        np.testing.assert_allclose(rec["median"], q[:, 1].numpy(), rtol=1e-9)
        np.testing.assert_allclose(rec["gamma"], o["log_gamma"].exp().numpy(), rtol=1e-12)

    def test_bag_moments_are_member_averages_and_quantiles_bracket_them(self):
        """Mean, first-passage mean and P(RUL<=300) of the bag are the members' averages; the bag mean equals the
        mean of the pooled mixture; each bag quantile lies between the members' quantiles."""
        rng = np.random.default_rng(1)
        outs = [member(rng) for _ in range(5)]
        rec = ensemble.mixture(outs, full=True)
        for key, src in (("mean", "mean"), ("passage", "passage_mean"), ("ctmc", "ctmc")):
            np.testing.assert_allclose(rec[key], torch.stack([o[src] for o in outs]).mean(0).numpy(), rtol=1e-12)
        g, mu, sd = (np.array(rec[k]) for k in ("gamma", "mu", "sd"))
        np.testing.assert_allclose(rec["mean"], 100 * (g * np.exp(mu + sd ** 2 / 2)).sum(-1), rtol=1e-10)
        qs = np.stack([quantiles(o["log_gamma"], o["mu"], o["sd"]).numpy() for o in outs])
        for c, key in enumerate(("lo", "median", "hi")):
            self.assertTrue((np.array(rec[key]) >= qs[:, :, c].min(0) - 1e-6).all())
            self.assertTrue((np.array(rec[key]) <= qs[:, :, c].max(0) + 1e-6).all())

    def test_bag_nll_never_exceeds_the_members_average(self):
        """Jensen: -log((1/M) sum p_m) <= (1/M) sum -log p_m at every query (contract NLL in seconds)."""
        rng = np.random.default_rng(2)
        outs = [member(rng) for _ in range(5)]
        rec = ensemble.mixture(outs, full=True)
        y = rng.uniform(100, 3000, 6)
        bag = score.nll(y, np.array(rec["gamma"]), np.array(rec["mu"]), np.array(rec["sd"]))
        each = np.mean([score.nll(y, o["log_gamma"].exp().numpy(), o["mu"].numpy(), o["sd"].numpy()) for o in outs], 0)
        self.assertTrue((bag <= each + 1e-12).all())

    def test_members_must_agree_on_query_events(self):
        rng = np.random.default_rng(3)
        a, b = member(rng), member(rng)
        b["events"] = b["events"][::-1]
        with self.assertRaises(ValueError):
            ensemble.mixture([a, b], full=False)


class Registration(unittest.TestCase):
    def test_a1r_and_bag_are_registered(self):
        """A1r is a Nonastreda configuration (queued right after A1); the bag is enabled, equal-weight, uncalibrated."""
        self.assertEqual(train.arch_spec("A1r"), ("F1", 1, {"embedding_reference": True}))
        self.assertTrue(any(c[2] == "A1r" and c[0] == "nonastreda" for c in jobs.configs()))
        self.assertEqual(jobs.PRIORITY["A1r"], 1)
        e = train.P["ensemble"]
        self.assertTrue(e["enabled"])
        self.assertIn("equal", e["weights"])
        self.assertIn("2026-11-28", e["registered"])


if __name__ == "__main__":
    unittest.main()
