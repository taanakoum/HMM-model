"""End-to-end WP09 fit lifecycle on synthetic tools (review 2026-11-28, finding 3), plus GPU checks.

run_task -> _run_locked -> fit_and_forecast -> refit_epochs -> calibration -> atomic write, with the
data loaders replaced by tiny synthetic tools. Every test states the requirement it verifies.
"""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic_wp09 as sy  # noqa: E402

from wp05.pilot import suites  # noqa: E402
from wp09 import jobs, score, train  # noqa: E402


class Lifecycle(unittest.TestCase):
    ARCH = "A1"

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tmp = Path(tempfile.mkdtemp())
        fold, s, tails, labels, events = sy.cohort(matwi_like=False, n_pass=16)
        cls.fold, cls.labels = fold, labels
        train_tails = {u: tails[u] for u in fold["train"]}
        train_labels = {e: y for e, y in labels.items() if e.split("/")[0] in fold["train"]}
        test_labels = {e: y for e, y in labels.items() if e.split("/")[0] in fold["test"]}
        import wp07_repair.inputs as ri

        cls.patches = [
            mock.patch.object(train, "OUT", cls.tmp),
            mock.patch.object(train, "load_outer", lambda ds, k: (fold, s, train_tails, train_labels)),
            mock.patch.object(train, "report_labels_for", lambda ds, units, series: test_labels),
            mock.patch.object(train.paths, "use_all_tool_caches", lambda **kw: None),
            mock.patch.object(ri, "events_for", lambda ds, series: events),
        ]
        for p in cls.patches:
            p.start()
        cls.status = {r: train.run_task("nonastreda", 0, cls.ARCH, 0, r, ceilings=sy.TINY, skip_freeze=True)
                      for r in train.ROLES}
        cls.res = {r: json.loads(train.result_path("nonastreda", 0, cls.ARCH, 0, r).read_bytes()) for r in train.ROLES}

    @classmethod
    def tearDownClass(cls):
        for p in cls.patches:
            p.stop()

    def test_every_role_writes_a_result_and_weights(self):
        """Each of the 5 fits writes its JSON atomically (no .tmp or .lock left) and its weights (.pt)."""
        for r in train.ROLES:
            self.assertTrue(self.status[r].startswith("done"), self.status[r])
            dest = train.result_path("nonastreda", 0, self.ARCH, 0, r)
            self.assertTrue(dest.with_suffix(".pt").exists())
        left = [p for p in self.tmp.rglob("*") if p.suffix in (".tmp", ".lock")]
        self.assertEqual(left, [])

    def test_refit_uses_median_inner_best_epochs_and_inner_calibration(self):
        """The refit runs each phase for the median (half up) of the 4 inner best epochs, with no monitor,
        and carries an interval scale and thresholds computed from the inner out-of-fold predictions."""
        expect = train.refit_epochs("nonastreda", 0, self.ARCH, 0, None)
        ref = self.res["refit"]
        self.assertEqual(ref["epochs"], expect)
        self.assertEqual({p: h["epochs_run"] for p, h in ref["history"].items()}, expect)
        self.assertEqual(ref["monitor_scope"], [])
        self.assertIn("interval_scale", ref["calibration"])
        self.assertEqual(ref["calibration"]["oof_tools"], 4)

    def test_refit_forecasts_the_full_view_suite_with_reported_labels(self):
        """Refit (unsealed): every test tool is forecast under the natural view and all 88 large-suite views,
        with test labels attached after training; training labels never include a test tool."""
        ref = self.res["refit"]
        want = {"physical/natural", *(n for n, _ in suites(large=True))}
        self.assertEqual(len(want), 88)
        self.assertFalse(set(ref["label_scope"]) & set(ref["query_scope"]))
        for u in self.fold["test"]:
            self.assertEqual(set(ref["predictions"][u]), want)
            y = ref["predictions"][u]["physical/natural"]["y"]
            ev = ref["predictions"][u]["physical/natural"]["events"]
            self.assertEqual(y, [self.labels.get(e) for e in ev])
        self.assertEqual(set(ref["adaptation"]), set(self.fold["test"]))

    def test_inner_fits_forecast_the_small_suite(self):
        """Inner fits forecast the 16 small-suite views of their validation tools (cheap, used for selection)."""
        want = {"physical/natural", *(n for n, _ in suites(False))}
        for r in train.ROLES[:4]:
            for views in self.res[r]["predictions"].values():
                self.assertEqual(set(views), want)

    def test_finished_fit_is_skipped_on_resume(self):
        """Re-running a finished fit under the same freeze returns 'skipped' and leaves the file untouched."""
        dest = train.result_path("nonastreda", 0, self.ARCH, 0, "inner0")
        before = dest.read_bytes()
        self.assertEqual(train.run_task("nonastreda", 0, self.ARCH, 0, "inner0", ceilings=sy.TINY, skip_freeze=True),
                         "skipped")
        self.assertEqual(dest.read_bytes(), before)

    def test_element_resume_runs_no_finished_fit(self):
        """jobs.run_element re-launches nothing that is already finished (resume, not restart)."""
        plan = dict(workers=2, elements=[[["nonastreda", 0, self.ARCH, 0]]])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(jobs, "JOBS", Path(d)), \
                mock.patch.object(jobs, "result_path", train.result_path), \
                mock.patch.object(jobs, "run_fit", side_effect=AssertionError("re-ran a finished fit")):
            (Path(d) / "p.json").write_text(json.dumps(plan))
            self.assertEqual(jobs.run_element(0, plan_name="p.json", freeze=None), 0)

    def test_saved_fit_rebuilds_and_reproduces_its_forecasts(self):
        """wp09.reforecast rebuilds every saved fit (weights + PCA map + condition module) and reproduces the
        stored forecasts exactly, for the natural view and an outage view: evaluation needs no re-fit."""
        from wp09 import reforecast

        _, s, _, _, events = sy.cohort(matwi_like=False, n_pass=16)
        for role in ("inner1", "refit"):
            res = self.res[role]
            saved = torch.load(train.result_path("nonastreda", 0, self.ARCH, 0, role).with_suffix(".pt"),
                               map_location="cpu", weights_only=False)
            core, cond = reforecast.rebuild(res, saved, s)
            for u in res["query_scope"]:
                for name in ("physical/natural", "physical/subset/FI"):
                    got = reforecast.forecast(core, cond, events, s, u, reforecast.views()[name])
                    self.assertEqual(got["events"], res["predictions"][u][name]["events"])
                    np.testing.assert_allclose(got["mean"], res["predictions"][u][name]["mean"], rtol=1e-12)

    def test_inner_selection_reads_these_results(self):
        """score.inner_selection computes an equal-tool OOF MAE from the inner files and selects this architecture."""
        mae, selected = score.inner_selection([self.res[r] for r in train.ROLES[:4]])
        self.assertIn(("nonastreda", 0, self.ARCH), mae)
        self.assertEqual(selected[("nonastreda", 0)], self.ARCH)
        self.assertTrue(np.isfinite(mae[("nonastreda", 0, self.ARCH)]))

    def test_refit_carries_the_registered_equal_weight_bag(self):
        """Idea 1: the refit stores the equal-weight mixture of its 4 inner fits and itself, for every test
        tool and all 88 views, uncalibrated, with the test labels attached after training (unsealed)."""
        ref = self.res["refit"]
        bag = ref["ensemble"]
        self.assertEqual(bag["members"], [train.task_id("nonastreda", 0, self.ARCH, 0, r) for r in train.ROLES])
        self.assertEqual((bag["weights"], bag["calibrated"]), ("equal", False))
        for u in self.fold["test"]:
            self.assertEqual(set(bag["predictions"][u]), set(ref["predictions"][u]))
            nat, own = bag["predictions"][u]["physical/natural"], ref["predictions"][u]["physical/natural"]
            self.assertEqual(nat["events"], own["events"])
            self.assertEqual(nat["y"], own["y"])
            self.assertEqual(len(nat["gamma"][0]), 5 * len(own["gamma"][0]))  # 5 members' components
            np.testing.assert_allclose(np.sum(nat["gamma"], 1), 1.0, rtol=1e-9)

    def test_bag_equals_the_average_of_the_saved_members(self):
        """The stored bag mean is the mean of the 5 members' forecasts rebuilt from their saved weights
        (no re-fit), and the refit member reproduces the refit's own stored forecast."""
        from wp09 import reforecast

        _, s, _, _, events = sy.cohort(matwi_like=False, n_pass=16)
        ref = self.res["refit"]
        means = {}
        for role in train.ROLES:
            saved = torch.load(train.result_path("nonastreda", 0, self.ARCH, 0, role).with_suffix(".pt"),
                               map_location="cpu", weights_only=False)
            core, cond = reforecast.rebuild(self.res[role], saved, s)
            means[role] = {u: reforecast.forecast(core, cond, events, s, u, reforecast.views()["physical/natural"])["mean"]
                           for u in self.fold["test"]}
        for u in self.fold["test"]:
            np.testing.assert_allclose(means["refit"][u], ref["predictions"][u]["physical/natural"]["mean"], rtol=1e-12)
            avg = np.mean([means[r][u] for r in train.ROLES], 0)
            self._check_more_views(u, s, events)
            # the bag forecasts all views of a tool in one padded batch: equal to single-view forecasts up to
            # float32 kernel rounding (measured <= 7e-8 relative)
            np.testing.assert_allclose(ref["ensemble"]["predictions"][u]["physical/natural"]["mean"], avg, rtol=1e-6)

    def _check_more_views(self, u, s, events):
        """The bag equals the members' average on outage views too (every 8th of the 88, incl. blocks and delays)."""
        from wp09 import reforecast

        ref = self.res["refit"]
        names = sorted(ref["ensemble"]["predictions"][u])[::8]
        rebuilt = []
        for role in train.ROLES:
            saved = torch.load(train.result_path("nonastreda", 0, self.ARCH, 0, role).with_suffix(".pt"),
                               map_location="cpu", weights_only=False)
            rebuilt.append(reforecast.rebuild(self.res[role], saved, s))
        for name in names:
            view = reforecast.views()[name]
            avg = np.mean([reforecast.forecast(c, cd, events, s, u, view)["mean"] for c, cd in rebuilt], 0)
            np.testing.assert_allclose(ref["ensemble"]["predictions"][u][name]["mean"], avg, rtol=1e-6, err_msg=name)

    def test_scoring_reports_the_bag_next_to_the_refit(self):
        """score treats '<arch>+bag' as its own arm with uncalibrated intervals (coverage90_cal == coverage90)."""
        ref = self.res["refit"]
        y = {e: v for e, v in self.labels.items()}
        for u in self.fold["test"]:
            p = ref["ensemble"]["predictions"][u]["physical/natural"]
            keep = [i for i, e in enumerate(p["events"]) if y.get(e, 0) > 0]
            pk = {k: [v[i] for i in keep] for k, v in p.items() if isinstance(v, list) and len(v) == len(p["events"])}
            m = score.tool_metrics(pk, np.array([y[p["events"][i]] for i in keep]), 1.0, {})
            self.assertEqual(m["coverage90_cal"], m["coverage90"])
            self.assertTrue(np.isfinite(m["nll"]))
        self.assertEqual(score.bag_arm(self.ARCH), self.ARCH + "+bag")

    def test_bag_failure_keeps_the_refit_and_write_recovers_it(self):
        """Audit I1: a failing bag never discards the trained refit (its .pt and JSON are written first, the error is
        recorded), and `python -B -m wp09.ensemble <ds> <fold> <arch> <seed> --write` then rebuilds the full bag."""
        import shutil
        from wp09 import ensemble

        tmp = Path(tempfile.mkdtemp())
        src = train.result_path("nonastreda", 0, self.ARCH, 0, "inner0").parent
        dst = tmp / src.relative_to(self.tmp)
        dst.mkdir(parents=True)
        for r in train.ROLES[:4]:
            for suffix in (".json", ".pt"):
                shutil.copy(src / f"{r}{suffix}", dst / f"{r}{suffix}")
        with mock.patch.object(train, "OUT", tmp), mock.patch.object(train, "bag", side_effect=RuntimeError("boom")):
            status = train.run_task("nonastreda", 0, self.ARCH, 0, "refit", ceilings=sy.TINY, skip_freeze=True)
            dest = train.result_path("nonastreda", 0, self.ARCH, 0, "refit")
            self.assertTrue(status.startswith("done"), status)
            r = json.loads(dest.read_bytes())
            self.assertTrue(dest.with_suffix(".pt").exists())
            self.assertIn("RuntimeError: boom", r["ensemble"]["error"])
            self.assertIn("bag: failed (RuntimeError)", r["warnings"])
            self.assertEqual(set(r["predictions"]), set(self.fold["test"]))
        with mock.patch.object(train, "OUT", tmp),                 mock.patch.object(sys, "argv", ["ensemble", "nonastreda", "0", self.ARCH, "0", "--write"]):
            ensemble.main()
            r2 = json.loads(dest.read_bytes())
        self.assertEqual(len(r2["ensemble"]["members"]), 5)
        self.assertNotIn("error", r2["ensemble"])
        self.assertFalse(any(w.startswith("bag: failed") for w in r2["warnings"]))
        for u in self.fold["test"]:
            self.assertEqual(set(r2["ensemble"]["predictions"][u]), set(r2["predictions"][u]))
            self.assertEqual(r2["ensemble"]["predictions"][u]["physical/natural"]["y"],
                             r2["predictions"][u]["physical/natural"]["y"])

    def test_independent_recompute_agrees_with_score_per_tool(self):
        """wp09.recompute's pure-Python metrics (MAE, MSE, near-end MAE, NLL in seconds, coverage, calibrated
        coverage, interval score) equal wp09.score.tool_metrics on these refit and bag forecasts."""
        from wp09 import recompute

        ref = self.res["refit"]
        truth = {e: y for e, y in self.labels.items() if y > 0}
        scale = ref["calibration"]["interval_scale"]
        for preds, sc in ((ref["predictions"], scale), (ref["ensemble"]["predictions"], 1.0)):
            for u in self.fold["test"]:
                p = preds[u]["physical/natural"]
                keep = [i for i, e in enumerate(p["events"]) if e in truth]
                pk = {k: [v[i] for i in keep] for k, v in p.items() if isinstance(v, list) and len(v) == len(p["events"])}
                m = score.tool_metrics(pk, np.array([truth[p["events"][i]] for i in keep]), sc, {})
                r = recompute.per_tool(p, truth, sc, train.P["near_end_s"])
                for a, b in (("mae", "mae_s"), ("mse", "mse_s2"), ("near", "near_end_mae_s"), ("nll", "nll"),
                             ("cov", "coverage90"), ("cov_cal", "coverage90_cal"), ("score", "interval_score_s")):
                    if m[b] is None:
                        self.assertIsNone(r[a], a)
                    else:
                        self.assertAlmostEqual(r[a], m[b], delta=1e-9 * max(1.0, abs(m[b])), msg=a)

    def test_every_fit_records_diagnostics_warnings_and_phase_times(self):
        """Each fit stores its health record (generalization on training vs prediction tools, fusion use, HMM stage
        progression), its runtime warnings, and per-phase wall times; with tiny ceilings, inner fits warn that
        phases stopped at the ceiling (not converged)."""
        for r in train.ROLES:
            res = self.res[r]
            d = res["diagnostics"]
            self.assertEqual(set(d) - {"reference"}, {"generalization", "fusion", "hmm"})
            self.assertEqual(set(d["generalization"]["per_tool"]["train_tools"]), set(res["fit_scope"] + res["monitor_scope"]))
            self.assertEqual(set(d["hmm"]), set(res["query_scope"]))
            self.assertTrue(all(h["wall_s"] >= 0 for h in res["history"].values()))
            self.assertIsInstance(res["warnings"], list)
        self.assertTrue(any("ceiling" in w for w in self.res["inner0"]["warnings"]))
        self.assertEqual("reference" in self.res["refit"]["diagnostics"], self.ARCH == "A1r")

    def test_post_run_report_reads_these_results(self):
        """wp09.diagnose summarises the 5 fits (inventory, convergence, gradients, overfitting, forecasts, fusion,
        bag vs refit) and renders the markdown report."""
        from wp09 import diagnose

        d = diagnose.report([self.res[r] for r in train.ROLES], [], 0)
        self.assertEqual(d["inventory"]["fits"], 5)
        self.assertEqual(d["inventory"]["per_architecture"][self.ARCH], {r: 1 for r in train.ROLES})
        self.assertEqual(set(d["convergence"][self.ARCH]), set(train.P["phase_ceilings"]))
        self.assertEqual(d["bag"][self.ARCH]["tools"], len(self.fold["test"]))
        self.assertIn("refit", d["overfitting"][self.ARCH])
        md = diagnose.markdown(d)
        for title in ("Convergence", "Gradients", "Overfitting", "Bag vs refit"):
            self.assertIn(title, md)


class LifecycleA1r(Lifecycle):
    """The same lifecycle for A1r (idea 2: embedding references): .pt rebuild, forecasts and bag reproduce."""

    ARCH = "A1r"

    def test_a1r_result_is_marked_and_rebuilds_with_reference_buffers(self):
        """A1r fits record embedding_reference=True and save the fit-tool fallback buffers with the weights."""
        self.assertTrue(all(self.res[r]["embedding_reference"] for r in train.ROLES))
        saved = torch.load(train.result_path("nonastreda", 0, "A1r", 0, "refit").with_suffix(".pt"),
                           map_location="cpu", weights_only=False)
        self.assertIn("fusion.adapters.fallback_I", saved["weights"])
        self.assertTrue(saved["weights"]["fusion.adapters.fallback_known_I"].any())


class LifecycleF2w16s(Lifecycle):
    """RCA IT-028: the same lifecycle for the stacked architecture F2w16s (wp09/stack.py). Every IT-027 fit crashed
    while writing its result (NaN in the ridge parameters) because no test ran a stacked fit through run_task: here
    all 5 roles write strict-JSON results, rebuild from .pt and reproduce the stacked forecasts, and bag."""

    ARCH = "F2w16s"

    def test_stacked_results_record_the_blend_of_neural_and_ridge(self):
        """Each role stores the fit-tool ridge (weight 0.5) and every forecast keeps the neural expected value and
        the ridge forecast, with mean = 0.5 * neural_mean + 0.5 * ridge on the natural and an outage view."""
        for r in train.ROLES:
            res = self.res[r]
            self.assertEqual(res["stack"]["weight"], 0.5)
            self.assertEqual(res["stack"]["units"], list(res["fit_scope"]))
            for u in res["query_scope"]:
                for name in ("physical/natural", "physical/subset/FI"):
                    p = res["predictions"][u][name]
                    self.assertTrue(np.isfinite(p["ridge"]).all())
                    np.testing.assert_allclose(p["mean"], 0.5 * np.array(p["neural_mean"]) + 0.5 * np.array(p["ridge"]),
                                               rtol=1e-12, atol=1e-9)


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class Gpu(unittest.TestCase):
    def fit(self, dev):
        fold, s, tails, labels, events = sy.cohort(matwi_like=False)
        known = {e: y for e, y in labels.items() if e.split("/")[0] in fold["train"]}
        with mock.patch.dict("os.environ", {"P14_DEVICE": dev}):
            return train.fit_and_forecast("nonastreda", 0, "A1", 0, "inner0", fold, s,
                                          {u: tails[u] for u in fold["train"]}, known, events, ceilings=sy.TINY), events

    def test_gpu_fit_is_reproducible(self):
        """Two identical GPU fits give identical weights (deterministic CUDA settings)."""
        (a, _), _ = self.fit("cuda")
        (b, _), _ = self.fit("cuda")
        self.assertEqual(a["device"], "cuda")
        self.assertEqual(a["weights_sha256"], b["weights_sha256"])

    def test_same_weights_give_the_same_forecast_on_cpu_and_gpu(self):
        """Device correctness: a trained model moved to the GPU forecasts what it forecasts on the CPU."""
        from wp05.batch import pack
        from wp05.replay import View, replay

        (r, core), events = self.fit("cpu")
        u = r["query_scope"][0]
        tr = replay(events[u], View("physical"))[0]
        b = pack([tr], core.fallback)
        b["c_event"] = torch.zeros((1, len(tr), 16))
        b["c_interval"] = b["c_event"]
        gpu = copy.deepcopy(core).to("cuda")
        gpu.map = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in core.map.items()}
        with torch.no_grad():
            m_cpu = core.forward_sequence(b)["mean"]
            m_gpu = gpu.forward_sequence(train.to_device(b, torch.device("cuda")))["mean"].cpu()
        torch.testing.assert_close(m_gpu, m_cpu, rtol=1e-4, atol=1e-3)

    def test_a1r_gpu_fit_is_reproducible(self):
        """A1r adds masked index assignments on the GPU; two identical A1r GPU fits still give identical weights."""
        fold, s, tails, labels, events = sy.cohort(matwi_like=False)
        known = {e: y for e, y in labels.items() if e.split("/")[0] in fold["train"]}
        shas = []
        with mock.patch.dict("os.environ", {"P14_DEVICE": "cuda"}):
            for _ in range(2):
                r, _ = train.fit_and_forecast("nonastreda", 0, "A1r", 0, "inner0", fold, s,
                                              {u: tails[u] for u in fold["train"]}, known, events, ceilings=sy.TINY)
                shas.append(r["weights_sha256"])
        self.assertEqual(shas[0], shas[1])

    def test_a1r_fit_and_bag_run_on_gpu_and_match_cpu(self):
        """A1r trains on CUDA (reference buffers and relative tokens on the device), and the bag computed on the
        GPU equals the bag computed on the CPU from the same weights (the refit builds it on its own device)."""
        from wp09 import ensemble, reforecast

        fold, s, tails, labels, events = sy.cohort(matwi_like=False)
        known = {e: y for e, y in labels.items() if e.split("/")[0] in fold["train"]}
        with mock.patch.dict("os.environ", {"P14_DEVICE": "cuda"}):
            r, core = train.fit_and_forecast("nonastreda", 0, "A1r", 0, "inner0", fold, s,
                                             {u: tails[u] for u in fold["train"]}, known, events, ceilings=sy.TINY)
        self.assertEqual(r["device"], "cuda")
        views = [(n, reforecast.views()[n]) for n in ("physical/natural", "physical/subset/FI")]
        u = r["query_scope"][:1]
        cond = core.condition_module
        gpu = ensemble.ensemble([(core, cond)] * 2, events, s, u, views, torch.device("cuda"))
        cpu_core, cpu_cond = ensemble.place(copy.deepcopy(core), copy.deepcopy(cond), torch.device("cpu"))
        cpu = ensemble.ensemble([(cpu_core, cpu_cond)] * 2, events, s, u, views, torch.device("cpu"))
        for name, _ in views:
            np.testing.assert_allclose(gpu[u[0]][name]["mean"], cpu[u[0]][name]["mean"], rtol=1e-4, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
