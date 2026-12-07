"""WP09 machinery: scopes, sealing, packing, scheduling, calibration, scoring lock and metrics."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import stats

from wp02.data import Release
from wp09 import jobs, paths, score, train


class Scopes(unittest.TestCase):
    def test_outer_folds_partition_and_roles(self):
        rel = Release()
        for ds in ("nonastreda", "matwi"):
            units = paths.all_units(ds)
            folds = rel.read(f"{ds}/folds.json")
            for k, f in enumerate(folds):
                seen = []
                for role in train.ROLES:
                    sp = train.roles_split(ds, k, f, role)
                    self.assertFalse(set(sp["fit"]) & set(sp["predict"]))
                    self.assertFalse(set(sp["monitor"]) & set(sp["predict"]))
                    self.assertFalse(set(sp["fit"]) & set(f["test"]) - set(sp["predict"]))
                    if role == "refit":
                        self.assertEqual(sp["sealed"], bool(train.P.get("seal_test", True)))
                        self.assertEqual(sp["predict"], sorted(f["test"]))
                        self.assertEqual(sp["fit"], sorted(f["train"]))
                    else:
                        self.assertFalse(set(sp["fit"] + sp["monitor"] + sp["predict"]) & set(f["test"]))
                        self.assertEqual(sp, train.roles_split(ds, k, f, role))  # deterministic
                        seen += sp["predict"]
                self.assertEqual(sorted(seen), sorted(f["train"]))  # each training tool OOF once
            self.assertEqual(sorted(u for f in folds for u in f["test"]), units)

    def test_all_tool_release_only_changes_scope(self):
        a, b = Release(), paths.AllToolRelease()
        self.assertEqual(a.read("matwi/physical-context.json"), b.read("matwi/physical-context.json"))
        f = b.read("matwi/folds.json")
        self.assertEqual(len(f[0]["train"]), 17)
        self.assertEqual(f[1:], a.read("matwi/folds.json")[1:])


class Packing(unittest.TestCase):
    def test_lpt_balance_and_coverage(self):
        with mock.patch.object(jobs, "JOBS", Path(tempfile.mkdtemp())), mock.patch.object(jobs, "PILOT", Path("none")):
            p = jobs.plan(workers=8, target_hours=3, studies=[])
        cs = [tuple(c) for e in p["elements"] for c in e]
        self.assertEqual(sorted(cs), sorted(jobs.configs()))
        # run datasets x 5 folds x (A0, A1, A1r, A2), + MATWI-only A1c x 5 folds when MATWI is in the run, per seed
        run = train.P["run_datasets"]
        self.assertEqual(len(cs), (len(run) * 5 * 4 + 5 * ("matwi" in run)) * len(train.P["seeds"]))
        self.assertEqual(train.P["seeds"], [0])  # user-authorized single-seed run (configs/wp09.json)

    def test_per_config_plan_puts_one_configuration_per_element(self):
        with mock.patch.object(jobs, "JOBS", Path(tempfile.mkdtemp())), mock.patch.object(jobs, "PILOT", Path("none")):
            p = jobs.plan(workers=4, target_hours=3, elements=len(jobs.configs()), studies=[])
        self.assertTrue(all(len(e) == 1 for e in p["elements"]))
        self.assertEqual(len(p["elements"]), len(jobs.configs()))

    def test_refit_waits_for_its_inner_fits(self):
        order = []
        tmp = Path(tempfile.mkdtemp())
        plan = dict(workers=3, elements=[[["matwi", 0, "A0", 0], ["matwi", 0, "A1", 0]]])
        (tmp / "plan.json").write_text(json.dumps(plan))

        def fake(ds, k, arch, seed, role):
            order.append((arch, role))
            return 0, 0.0

        with mock.patch.object(jobs, "JOBS", tmp), mock.patch.object(jobs, "run_fit", fake), \
                mock.patch.object(jobs, "result_path", lambda *a: tmp / "never.json"):
            self.assertEqual(jobs.run_element(0), 0)
        self.assertEqual(len(order), 10)
        for arch in ("A0", "A1"):
            i = order.index((arch, "refit"))
            self.assertEqual(sum(1 for a, r in order[:i] if a == arch and r != "refit"), 4)

    def test_failed_fit_propagates_and_blocks_its_refit(self):
        tmp = Path(tempfile.mkdtemp())
        (tmp / "plan.json").write_text(json.dumps(dict(workers=2, elements=[[["nonastreda", 1, "A2", 2]]])))
        calls = []

        def fake(ds, k, arch, seed, role):
            calls.append(role)
            return (1 if role == "inner2" else 0), 0.0

        with mock.patch.object(jobs, "JOBS", tmp), mock.patch.object(jobs, "run_fit", fake), \
                mock.patch.object(jobs, "result_path", lambda *a: tmp / "never.json"):
            self.assertEqual(jobs.run_element(0), 1)
        self.assertNotIn("refit", calls)


class Calibration(unittest.TestCase):
    def test_interval_scale_reaches_nominal_coverage(self):
        tmp = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(0)
        for r in range(4):
            y = np.exp(rng.normal(7, 0.6, 50))
            med = np.full(50, np.exp(7.0))
            pred = dict(y=y.tolist(), median=med.tolist(), lo=(med * np.exp(-0.5)).tolist(),
                        hi=(med * np.exp(0.5)).tolist(), mean=med.tolist(), ctmc=rng.random(50).tolist(),
                        neural=rng.random(50).tolist())
            path = tmp / f"inner{r}.json"
            path.write_text(json.dumps(dict(predictions={f"u{r}": {"physical/natural": pred}})))
        with mock.patch.object(train, "result_path", lambda ds, k, a, s, role: tmp / f"{role}.json"):
            c = train.calibration("matwi", 0, "A2", 0)
        # true 5-95% half-width in log space is 1.645*0.6 = 0.987; raw half-width 0.5 -> s ~ 1.97
        self.assertAlmostEqual(c["interval_scale"], 1.97, delta=0.2)
        self.assertFalse(c["interval_scale_capped"])


class Scoring(unittest.TestCase):
    def test_test_scope_is_locked_without_unlock(self):
        """With seal_test on, test scoring refuses without an unlock record."""
        with mock.patch.dict(score.P, {"seal_test": True}),                 mock.patch.object(score, "UNLOCK", Path(tempfile.mkdtemp()) / "absent.json"):
            with self.assertRaises(SystemExit):
                score.unlocked()

    def test_unlock_must_name_current_freeze(self):
        tmp = Path(tempfile.mkdtemp())
        (tmp / "u.json").write_text(json.dumps(dict(freeze_sha256="0" * 64, reviewer="r")))
        (tmp / "f.json").write_text("{}")
        with mock.patch.dict(score.P, {"seal_test": True}), mock.patch.object(score, "UNLOCK", tmp / "u.json"),                 mock.patch.object(paths, "FREEZE", tmp / "f.json"):
            with self.assertRaises(SystemExit):
                score.unlocked()

    def test_unsealed_run_scores_without_unlock(self):
        """seal_test=false (user instruction 2026-11-28): scoring needs no unlock and says so."""
        with mock.patch.dict(score.P, {"seal_test": False}),                 mock.patch.object(score, "UNLOCK", Path(tempfile.mkdtemp()) / "absent.json"):
            self.assertIn("unsealed", score.unlocked())

    def test_rmse_is_root_of_mean_tool_mse(self):
        """Contract 18.5: tools with errors (3, 3) and (0, 4) give sqrt((9 + 8) / 2), not mean(3, sqrt(8))."""
        m1 = score.tool_metrics(dict(mean=[13.0, 13.0], passage=[10, 10], lo=[5, 5], median=[10, 10], hi=[20, 20]),
                                np.array([10.0, 10.0]), 1.0, {})
        m2 = score.tool_metrics(dict(mean=[10.0, 14.0], passage=[10, 10], lo=[5, 5], median=[10, 10], hi=[20, 20]),
                                np.array([10.0, 10.0]), 1.0, {})
        self.assertAlmostEqual(score.root_mean_tool_mse([m1["mse_s2"], m2["mse_s2"]]), np.sqrt((9 + 8) / 2))
        self.assertNotAlmostEqual(score.root_mean_tool_mse([m1["mse_s2"], m2["mse_s2"]]),
                                  np.mean([m1["rmse_s"], m2["rmse_s"]]))

    def test_mixture_nll_matches_scipy(self):
        y = np.array([150.0, 900.0])
        g = np.array([[0.3, 0.7], [0.5, 0.5]])
        mu = np.array([[0.2, 1.5], [2.0, 2.5]])
        sd = np.array([[0.4, 0.6], [0.3, 0.9]])
        ref = -np.log((g * stats.lognorm.pdf(y[:, None], s=sd, scale=100 * np.exp(mu))).sum(1))
        np.testing.assert_allclose(score.nll(y, g, mu, sd), ref, rtol=1e-10)

    def test_tool_metrics_hand_values(self):
        p = dict(mean=[100, 300], passage=[150, 250], lo=[50, 100], median=[100, 200], hi=[200, 400])
        m = score.tool_metrics(p, np.array([120.0, 500.0]), 1.0, {})
        self.assertEqual(m["mae_s"], (20 + 200) / 2)
        self.assertEqual(m["coverage90"], 0.5)
        self.assertEqual(m["coverage90_cal"], 0.5)
        self.assertAlmostEqual(m["interval_score_s"], ((150 + 0) + (300 + 20 * 100)) / 2)


class Freeze(unittest.TestCase):
    def test_check_freeze_detects_any_change(self):
        tmp = Path(tempfile.mkdtemp())
        f = tmp / "freeze.json"
        f.write_text(json.dumps(dict(code_sha256={"configs/wp09.json": "0" * 64}, artifact_sha256={})))
        with mock.patch.object(paths, "FREEZE", f):
            with self.assertRaises(RuntimeError):
                train.check_freeze()




class ReviewFixes(unittest.TestCase):
    """reviews/WP09-review-01.md findings 1 and 2."""

    def test_per_fit_lock_is_exclusive(self):
        # The lock excludes other SLURM array tasks (and processes outside SLURM). It deliberately does NOT exclude a
        # second process of the SAME task: a requeued element reclaims its own lock (train.acquire). Within one
        # element each fit is queued once (wp09/jobs.py run_element), so that cannot run a fit twice. The task id is
        # fixed explicitly here so the test means the same thing on a laptop and inside a SLURM job.
        for holder, other in (("-", "-"), ("100_0", "100_1"), ("100_0", "200_0")):
            dest = Path(tempfile.mkdtemp()) / "x" / "inner0.json"
            with mock.patch.object(train, "slurm_task", return_value=holder):
                first = train.acquire(dest)
            self.assertIsNotNone(first)
            with mock.patch.object(train, "slurm_task", return_value=other):
                self.assertIsNone(train.acquire(dest))  # another process / task cannot take it
            first.unlink()
            with mock.patch.object(train, "slurm_task", return_value=other):
                self.assertIsNotNone(train.acquire(dest))

    def test_per_fit_lock_is_reclaimed_by_its_requeued_task(self):
        dest = Path(tempfile.mkdtemp()) / "x" / "inner0.json"
        with mock.patch.object(train, "slurm_task", return_value="100_3"):
            self.assertIsNotNone(train.acquire(dest))
            self.assertIsNotNone(train.acquire(dest))  # same SLURM task again = requeued element

    def test_inner_results_from_another_freeze_are_rejected(self):
        tmp = Path(tempfile.mkdtemp())
        for r in range(4):
            (tmp / f"inner{r}.json").write_text(json.dumps(dict(freeze_sha256="old", history={})))
        with mock.patch.object(train, "result_path", lambda ds, k, a, s, role: tmp / f"{role}.json"):
            with self.assertRaises(RuntimeError):
                train.refit_epochs("matwi", 0, "A2", 0, "new")
            with self.assertRaises(RuntimeError):
                train.calibration("matwi", 0, "A2", 0, "new")

    def test_resume_counts_only_current_freeze(self):
        tmp = Path(tempfile.mkdtemp())
        (tmp / "r.json").write_text(json.dumps(dict(freeze_sha256="old")))
        with mock.patch.object(jobs, "result_path", lambda *a: tmp / "r.json"):
            self.assertFalse(jobs.finished(("matwi", 0, "A0", 0), "inner0", "new"))
            self.assertTrue(jobs.finished(("matwi", 0, "A0", 0), "inner0", "old"))

    def test_named_plans_are_immutable(self):
        tmp = Path(tempfile.mkdtemp())
        with mock.patch.object(jobs, "JOBS", tmp), mock.patch.object(jobs, "PILOT", Path("none")):
            jobs.plan(8, 3, name="plan-a.json")
            with self.assertRaises(FileExistsError):
                jobs.plan(8, 3, name="plan-a.json")


class RucheEncoders(unittest.TestCase):
    """Encoders are fetched on the Ruche login node and verified against audited checksums."""

    def _fake_cache(self, corrupt=None):
        home = Path(tempfile.mkdtemp())
        spec = json.loads(paths.ENCODERS.read_bytes())["encoders"]
        digests = {}
        for kind, e in spec.items():
            d = home / "hub" / ("models--" + e["repo"].replace("/", "--")) / "snapshots" / e["revision"]
            for name in e["files"]:
                f = d / name
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(f"{kind}/{name}".encode() + (b"x" if (kind, name) == corrupt else b""))
                digests[(kind, name)] = __import__("hashlib").sha256(f"{kind}/{name}".encode()).hexdigest()
        fake = {"encoders": {k: dict(e, files={n: digests[(k, n)] for n in e["files"]}) for k, e in spec.items()}}
        cfg = home / "encoders.json"
        cfg.write_text(json.dumps(fake))
        return home, cfg

    @staticmethod
    def _env(home):
        # paths.hub_snapshot (like huggingface_hub) prefers HF_HUB_CACHE over HF_HOME/hub, and slurm/env.sh exports
        # HF_HUB_CACHE on Ruche: point both at the fake cache, or the test reads the real one.
        return {"HF_HOME": str(home), "HF_HUB_CACHE": str(Path(home) / "hub")}

    def test_hub_snapshot_verifies_every_file(self):
        home, cfg = self._fake_cache()
        with mock.patch.dict("os.environ", self._env(home)), mock.patch.object(paths, "ENCODERS", cfg):
            for kind in ("force", "image", "text"):
                self.assertTrue(paths.hub_snapshot(kind).is_dir())
                self.assertTrue(str(paths.hub_snapshot(kind)).startswith(str(home)))
        home, cfg = self._fake_cache(corrupt=("text", "model.safetensors"))
        with mock.patch.dict("os.environ", self._env(home)), mock.patch.object(paths, "ENCODERS", cfg):
            with self.assertRaises(ValueError):
                paths.hub_snapshot("text")
        with mock.patch.dict("os.environ", self._env(Path(tempfile.mkdtemp()))):
            with self.assertRaises(FileNotFoundError):
                paths.hub_snapshot("force")

    def test_prefetch_requests_exact_pinned_files_and_refuses_compute_nodes(self):
        from wp09 import prefetch

        home, cfg = self._fake_cache()
        calls = []
        fake_hub = mock.MagicMock(hf_hub_download=lambda **kw: calls.append(kw))
        with mock.patch.dict("sys.modules", {"huggingface_hub": fake_hub}),                 mock.patch.dict("os.environ", self._env(home), clear=False), mock.patch.object(paths, "ENCODERS", cfg):
            import os
            os.environ.pop("SLURM_JOB_ID", None)
            prefetch.main()
            spec = json.loads(cfg.read_bytes())["encoders"]
            self.assertEqual(len(calls), sum(len(e["files"]) for e in spec.values()))
            self.assertTrue(all(c["revision"] == spec[k]["revision"] for k in spec for c in calls if c["repo_id"] == spec[k]["repo"]))
            self.assertTrue(all(c["cache_dir"] == str(home / "hub") for c in calls))  # downloads go to the configured cache
            with mock.patch.dict("os.environ", {"SLURM_JOB_ID": "1"}):
                with self.assertRaises(SystemExit):
                    prefetch.main()

    def test_pinned_revisions_match_the_audited_encoder_contract(self):
        spec = json.loads(paths.ENCODERS.read_bytes())["encoders"]
        wp04 = json.loads((paths.ROOT / "configs/wp04.json").read_bytes())
        for kind in ("force", "image", "text"):
            self.assertEqual(spec[kind]["revision"], wp04[kind]["revision"])
            self.assertIn("model.safetensors", spec[kind]["files"])

    def test_raw_root_follows_p14_data(self):
        with mock.patch.dict("os.environ", {"P14_DATA": "/workdir/x/p14_data"}):
            self.assertEqual(paths.raw_root().as_posix(), "/workdir/x/p14_data")


class ReviewTwoFixes(unittest.TestCase):
    """reviews/WP09-review-02.md findings."""

    def test_requeued_element_takes_over_its_own_lock_only(self):
        dest = Path(tempfile.mkdtemp()) / "inner0.json"
        with mock.patch.dict("os.environ", {"SLURM_ARRAY_JOB_ID": "77", "SLURM_ARRAY_TASK_ID": "3"}):
            self.assertIsNotNone(train.acquire(dest))
            self.assertIsNotNone(train.acquire(dest))  # same element after requeue
        with mock.patch.dict("os.environ", {"SLURM_ARRAY_JOB_ID": "77", "SLURM_ARRAY_TASK_ID": "4"}):
            self.assertIsNone(train.acquire(dest))  # another element must wait

    def test_only_missing_plan_skips_complete_configurations(self):
        """jobs.missing (the --only-missing path) keeps a configuration unless all 5 of its fits are finished under
        the current freeze, and keeps unfinished study fits only."""
        tmp = Path(tempfile.mkdtemp())
        cs = jobs.configs()
        complete, partial = cs[0], cs[1]
        finished = {(complete, r) for r in train.ROLES} | {(partial, r) for r in train.ROLES[:4]}  # partial: no refit
        studies = jobs.study_tasks()
        with mock.patch.object(jobs, "finished", lambda c, role, freeze: freeze == "f" and (tuple(c), role) in finished),                 mock.patch.object(jobs, "study_done", lambda t, freeze: t == studies[0]):
            todo, st = jobs.missing(cs, studies, "f")
            again, _ = jobs.missing(cs, studies, "other-freeze")
        self.assertEqual(set(todo), set(cs) - {complete})
        self.assertIn(partial, todo)
        self.assertEqual(st, studies[1:])
        self.assertEqual(set(again), set(cs))  # results of another freeze never count as finished
        with mock.patch.object(jobs, "JOBS", tmp), mock.patch.object(jobs, "PILOT", Path("none")):
            p = jobs.plan(4, 3, len(todo), "plan-x.json", todo, studies=[])
        self.assertEqual({tuple(c) for e in p["elements"] for c in e}, set(cs) - {complete})

    def test_recompute_completeness_uses_registered_seeds(self):
        src = (Path(train.ROOT) / "wp09/recompute.py").read_text(encoding="utf8")
        self.assertIn('protocol["seeds"]', src)
        self.assertNotIn("!= 3", src)

    def test_freeze_identity_is_content_only(self):
        src = (Path(train.ROOT) / "wp09/freeze.py").read_text(encoding="utf8")
        self.assertNotIn("strftime", src)


if __name__ == "__main__":
    unittest.main()
