import copy
import unittest

import numpy as np
import torch

from wp05.batch import pack
from wp05.fusion import Fusion, losses
from wp05.pilot import cohort, source_reference
from wp05.replay import Event, Reading, Report, Sampler, View, replay, training_view


class OutageReplay(unittest.TestCase):
    def test_empty_query_does_not_advance_packet_rng(self):
        f1 = Reading("F", "f1", 1.0, None)
        f2 = Reading("F", "f2", 2.0, None)
        events = [Event("one", 1, 1.0, (f1,)), Event("two", 2, 2.0, (f2,))]
        first, second = Sampler([0]), Sampler([0])
        view = View("feed", "packet")
        original, _ = replay(events, view, first)
        with_query, _ = replay(
            [events[0], Event("empty", 1, 1.0), events[1]], view, second
        )
        self.assertEqual(first.state(), second.state())
        self.assertEqual(original, [p for p in with_query if p.event != "empty"])
        self.assertEqual(with_query[1].readings, {})

    def test_separately_delivered_report_keeps_its_image_delay(self):
        image = Reading("I", "photo", 1.0, None)
        report = Report(
            "report", ("photo",), {("photo",): Reading("T", "report", 1.0, None)}
        )
        events = [
            Event("image", 1, 1.0, (image,)),
            Event("text", 2, 2.0, (), report),
            Event("query3", 3, 3.0),
            Event("query4", 4, 4.0),
        ]
        # A feed outage hides the photo but allows the first usable evidence
        # to arrive through the report, retaining its original one-operation lag.
        packets, _ = replay(events, View("feed", "permanent", "T", delay=2))
        self.assertEqual(
            [(p.op, p.ancestry) for p in packets if p.readings],
            [(4, {"T": ("photo",)})],
        )
        natural, _ = replay(events, View("feed", delay=2))
        self.assertEqual(
            [(p.op, set(p.readings)) for p in natural if p.readings], [(3, {"I"})]
        )
        self.assertEqual([p.op for p in natural if p.event == "text/delayed"], [4])
        physical, _ = replay(events, View("physical", "permanent", "T", delay=2))
        self.assertFalse(any(p.readings for p in physical))

    def test_native_quality_and_unavailable_raw_feed(self):
        from wp05.quality import force_quality, image_quality, report_quality
        from PIL import Image

        x = np.array([[0.0, 1.0, np.nan], [0.0, 2.0, np.nan], [1.0, 3.0, np.nan]])
        q = force_quality(x, np.array([0.0, 1.0, 3.0]), 1.0)
        np.testing.assert_allclose(q, [1 / 3, np.nan, 0.5, 1 / 3, 0.25], equal_nan=True)
        q = image_quality(Image.new("RGB", (16, 16), "white"), (0, 0, 16, 16))
        np.testing.assert_allclose(q, [1, 0, 1, 0, 1 - 16 / 224])
        text = "Measured force RMS over complete observed chunks: Fx 2.000 N."
        np.testing.assert_allclose(
            report_quality(text, [1, 0, 0], 10, ["s"], [1], 1), [0, 0, 0, 0, 0]
        )
        with self.assertRaises(ValueError):
            report_quality(text, [1, 0, 0], 10, ["s"], [2], 1)
        src = Reading("F", "s", 1, None, False)
        r = Reading("T", "r", 1, None)
        p, _ = replay(
            [Event("e", 1, 1, (src,), Report("r", ("s",), {("s",): r}))], View("feed")
        )
        self.assertEqual(set(p[0].readings), {"T"})

    def test_report_variants_delivery_dedup_and_clock(self):
        f = Reading("F", "force", 2.0, None)
        i = Reading("I", "photo", 2.0, None)
        parents = ("force", "photo")
        variants = {
            k: Reading("T", "report", 2.0, k)
            for k in (parents, parents[:1], parents[1:])
        }
        r = Report("r", parents, variants)
        events = [
            Event("joint", 1, 2, (f, i), r),
            Event("repeat", 2, 7, (i,), r),
            Event("query", 3, 10),
        ]
        for p, want in (("feed", parents), ("physical", ("force",))):
            a, _ = replay(events, View(p, "permanent", "FT"))
            self.assertEqual(a[0].readings["T"].payload, want)
            self.assertEqual(a[0].ancestry["T"], want)
            self.assertFalse(a[1].readings)
            self.assertEqual([j.time for j in a], [2, 7, 10])
        a, _ = replay(events, View("physical", "permanent", "T"))
        self.assertFalse(any(j.readings for j in a))
        single = Report("later", ("photo",), {("photo",): variants[("photo",)]})
        a, _ = replay(
            [Event("p", 1, 2, (i,)), Event("r", 2, 6, (), single)], View("feed")
        )
        self.assertEqual(a[1].readings, {})
        with self.assertRaises(ValueError):
            replay([Event("future", 1, 0, (), r)], View("feed"))

    def test_delays_blocks_and_keyed_resume(self):
        i = Reading("I", "im", 1, None)
        r = Report("r", ("im",), {("im",): Reading("T", "r", 1, None)})
        events = [
            Event(str(n), n, n, (i,) if n == 1 else (), r if n == 1 else None)
            for n in range(1, 5)
        ]
        a, _ = replay(events, View("feed", delay=2))
        self.assertEqual(
            [(j.op, j.time, j.query, set(j.readings)) for j in a if j.readings],
            [(3, 3, False, {"I", "T"})],
        )
        self.assertFalse(next(j for j in a if j.readings).interaction)
        _, why = replay(
            events, View("feed", "fixed_block", onset=5, length=1, hidden="FIT")
        )
        self.assertEqual(why, ["onset_not_reached"])
        v, rng = training_view(0, "outer", "inner", 7, "u")
        state = rng.state()
        seq = rng.rng.random(12)
        rng.restore(state)
        np.testing.assert_array_equal(seq, rng.rng.random(12))
        self.assertEqual(training_view(0, "outer", "inner", 7, "u")[0], v)
        masks = []
        for _ in range(2):
            a, _ = replay(events, View("feed", "packet"), Sampler([5, "unit"]))
            masks.append([p.requested for p in a])
        self.assertEqual(*masks)


class FusionInvariants(unittest.TestCase):
    def test_source_balanced_whitening_and_rank_guard(self):
        from wp05.observation import fit_map, project

        t = lambda v: torch.tensor(v, dtype=torch.double).reshape(-1, 2)
        groups = {
            "a": {"full": t([[0, 0], [2, 0]]), "subset": t([[0, 2]])},
            "b": {"full": t([[8, 6]] * 5), "empty": t([])},
        }
        m = fit_map(groups, ["a", "b"], 2)
        x = np.array([[0, 0], [2, 0], [0, 2], [8, 6]])
        w = np.array([1 / 8, 1 / 8, 1 / 4, 1 / 2])
        np.testing.assert_allclose(m["mu"], w @ x)
        z = project(m, t(x), torch.ones(4, dtype=torch.bool)).numpy()
        np.testing.assert_allclose((z.T * w) @ z, np.eye(2), atol=1e-12)
        self.assertTrue((m["V"][m["V"].abs().argmax(0), torch.arange(2)] > 0).all())
        with self.assertRaises(ValueError):
            fit_map(groups, ["a"], 2)
        with self.assertRaises(ValueError):
            fit_map({"a": {"full": t([[1, 1], [2, 2]])}}, ["a"], 2)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        series, _ = cohort(0, 4)
        cls.fb = source_reference(series)
        cls.events = series["0-00"][:4]
        cls.model = Fusion("F1").eval()
        cls.model.fit_scales(
            {k: pack([replay(v, View("feed"))[0]], cls.fb) for k, v in series.items()},
            list(series),
        )

    def forward_events(self, events, view):
        p, _ = replay(events, view)
        b = pack([p], self.fb)
        return self.model(b), b

    def test_zero_time_and_prior_context(self):
        before = self.events[:2]
        empty = Event("tie", 2, before[-1].time)
        a, _ = self.forward_events(before, View("feed"))
        b, _ = self.forward_events(before + [empty], View("feed"))
        self.assertFalse(b["active"][0, -1])
        self.assertEqual(b["h"][0, -1].count_nonzero(), 0)
        torch.testing.assert_close(b["last"][0, -1], a["last"][0, -1])
        torch.testing.assert_close(
            b["direct"][0, -1], a["direct"][0, -1], atol=1e-6, rtol=1e-6
        )
        torch.testing.assert_close(b["chi_pre"][0, -1], a["chi_post"][0, -1])
        altered = copy.deepcopy(before)
        for r in altered[-1].raw:
            r.payload["x"] *= -10
        c, _ = self.forward_events(altered, View("feed"))
        torch.testing.assert_close(c["chi_pre"][0, -1], a["chi_pre"][0, -1])
        torch.testing.assert_close(
            c["status_context"][0, -1], a["status_context"][0, -1]
        )
        self.assertFalse(torch.allclose(c["chi_post"][0, -1], a["chi_post"][0, -1]))

    def test_padded_nans_small_subsets_and_gradients(self):
        p, _ = replay(self.events, View("feed", "permanent", "F"))
        b = pack([p, p[:2]], self.fb)
        b["x"]["F"].requires_grad_()
        a = self.model(b)
        self.assertTrue((a["weights"][a["active"]][:, 0] == 1).all())
        self.assertEqual(a["weights"][..., 1:].count_nonzero(), 0)
        self.assertEqual(a["reliability"][..., 1:].count_nonzero(), 0)
        a["direct"][0, 0].sum().backward()
        self.assertEqual(b["x"]["F"].grad[0, 1:].count_nonzero(), 0)
        self.assertTrue(b["x"]["F"].grad.isfinite().all())
        noise = copy.deepcopy(b["x"]["I"])
        b["x"]["I"] = noise.fill_(torch.nan)
        torch.testing.assert_close(self.model(b)["direct"], a["direct"])
        sparse = pack(
            [replay(self.events, View("physical", "permanent", "T"))[0]], self.fb
        )
        out = self.model(sparse)
        self.assertEqual(out["active"].count_nonzero(), 0)
        loss = losses(
            out, torch.tensor([[100.0, 0.0, float("nan"), 75.0]]), sparse["query"]
        )
        self.assertTrue(loss.isfinite())

    def test_outage_keeps_history_and_rebuilds_reference(self):
        p, _ = replay(
            self.events,
            View("physical", "fixed_block", onset=2, length=2, hidden="FIT"),
        )
        b = pack([p], self.fb)
        a = self.model(b)
        self.assertTrue(a["seen"][0, 1:3].all())
        self.assertFalse(a["active"][0, 1:3].any())
        np.testing.assert_allclose(
            b["physical"][0, 3, 8:16],
            self.events[3].raw[0].payload["absolute"][0]
            - self.events[0].raw[0].payload["absolute"][0],
            atol=1e-6,
        )
        p, _ = replay(self.events, View("feed", "permanent", "I"))
        b = pack([p], self.fb)
        self.assertFalse(b["physical"].isfinite().any())
