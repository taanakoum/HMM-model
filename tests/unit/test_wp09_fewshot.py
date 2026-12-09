"""WP09 few-shot studies, A1c condition dropout, adaptation diagnostic and the RUL-Fuse audit items.

Every test states the requirement it verifies. Trainer tests use tiny synthetic tools (synthetic_wp09)
so they run on a laptop without the Ruche feature caches.
"""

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

from wp09 import fewshot, jobs, train  # noqa: E402


def fit(arch="A1", ds="matwi", labels_override=None, split=None, n_pass=16):
    torch.set_num_threads(2)
    fold, s, tails, labels, events = sy.cohort(matwi_like=ds == "matwi", n_pass=n_pass)
    known = {e: y for e, y in labels.items() if e.split("/")[0] in fold["train"]}
    known.update(labels_override or {})
    return fit_and(ds, arch, fold, s, {u: tails[u] for u in fold["train"]}, known, events, split), (fold, s, events)


def fit_and(ds, arch, fold, s, tails, labels, events, split):
    return train.fit_and_forecast(ds, 0, arch, 0, "study" if split else "inner0", fold, s, tails, labels, events,
                                  ceilings=sy.TINY, split=split)


class RulFuseAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (cls.result, cls.core), (cls.fold, cls.s, cls.events) = fit()

    def test_missing_force_event_supplies_no_hmm_evidence_and_no_gate_weight(self):
        """RUL-Fuse item 1: a pass end without a real force recording (a copied Nonastreda file) must not be
        weighted as fresh force evidence; the HMM only propagates time there (unit emission)."""
        from wp05.batch import pack
        from wp05.replay import View, replay

        u = self.fold["test"][0]
        tr = replay(self.events[u], View("physical"))[0]
        b = pack([tr], self.core.fallback)
        b["c_event"] = torch.zeros((1, len(tr), 16))
        b["c_interval"] = b["c_event"]
        f = self.core.fusion(b, b["c_event"])
        z, pkt, ci, dt, valid, _ = self.core.encode(b)
        filtered, *_ = self.core.hmm(z, pkt, ci, dt, valid)
        empty = [j for j, p in enumerate(tr) if not p.readings]
        forced = [j for j, p in enumerate(tr) if "F" in p.readings]
        self.assertTrue(empty and forced)
        for j in empty:
            self.assertFalse(bool(f["fresh"][0, j].any()))
            self.assertTrue(torch.equal(f["weights"][0, j], torch.zeros(3)))
            self.assertTrue(torch.equal(filtered.log_b[0, j], torch.zeros_like(filtered.log_b[0, j])))
        for j in forced:
            self.assertGreater(float(f["weights"][0, j, 0]), 0)
            self.assertFalse(torch.equal(filtered.log_b[0, j], torch.zeros_like(filtered.log_b[0, j])))

    def test_old_photo_is_not_fresh_at_later_pass_ends(self):
        """RUL-Fuse item 1 (photo age): a photo is evidence only at the event that delivers it; later pass ends
        see it through the aged history, never as fresh image evidence."""
        from wp05.batch import pack
        from wp05.replay import View, replay

        u = self.fold["test"][0]
        tr = replay(self.events[u], View("physical"))[0]
        f = self.core.fusion(pack([tr], self.core.fallback), torch.zeros((1, len(tr), 16)))
        for j, p in enumerate(tr):
            self.assertEqual(bool(f["fresh"][0, j, 1]), "I" in p.readings)

    def test_refit_never_selects_a_checkpoint(self):
        """RUL-Fuse item 6: the refit (no monitor) runs a fixed number of epochs and reports that number."""
        fold, s, tails, labels, events = sy.cohort()
        known = {e: y for e, y in labels.items() if e.split("/")[0] in fold["train"]}
        epochs = {"fusion": 2, "hmm": 1, "expert": 1, "joint": 1}
        r, _ = train.fit_and_forecast("matwi", 0, "A1", 0, "refit", fold, s, {u: tails[u] for u in fold["train"]},
                                      known, events, epochs=epochs, ceilings=sy.TINY)
        self.assertEqual(r["monitor_scope"], [])
        self.assertEqual({p: h["epochs_run"] for p, h in r["history"].items()}, epochs)
        self.assertEqual({p: h["best_epoch"] for p, h in r["history"].items()}, epochs)
        self.assertEqual(r["sealed"], bool(train.P.get("seal_test", True)))


class Unsealed(unittest.TestCase):
    """configs/wp09.json seal_test=false: test labels are reported, never trained on."""

    def test_protocol_is_unsealed_and_nonastreda_first(self):
        """The registered run is unsealed and Nonastreda-only (user instruction 2026-11-28)."""
        self.assertFalse(train.P["seal_test"])
        self.assertEqual(train.P["run_datasets"], ["nonastreda"])
        self.assertEqual({c[0] for c in jobs.configs()}, {"nonastreda"})

    def test_report_labels_cannot_change_any_forecast(self):
        """Refit with and without (and with wrong) report labels gives identical forecasts and weights:
        test labels reach the output only."""
        fold, s, tails, labels, events = sy.cohort()
        known = {e: y for e, y in labels.items() if e.split("/")[0] in fold["train"]}
        test_labels = {e: y for e, y in labels.items() if e.split("/")[0] in fold["test"]}
        epochs = {"fusion": 2, "hmm": 1, "expert": 1, "joint": 1}
        for arch in ("A1", "A1r"):  # A1r: references are built from inputs only, never from labels
            outs = []
            for rep_ in (None, test_labels, {e: 1.0 for e in test_labels}):
                r, _ = train.fit_and_forecast("matwi", 0, arch, 0, "refit", fold, s, {u: tails[u] for u in fold["train"]},
                                              known, events, epochs=epochs, ceilings=sy.TINY, report_labels=rep_)
                outs.append(r)
            for r in outs[1:]:
                self.assertEqual(r["weights_sha256"], outs[0]["weights_sha256"], arch)
                for u in fold["test"]:
                    for v in r["predictions"][u]:
                        self.assertEqual(r["predictions"][u][v]["mean"], outs[0]["predictions"][u][v]["mean"], arch)
        u = fold["test"][0]
        y = outs[1]["predictions"][u]["physical/natural"]["y"]
        self.assertTrue(any(v is not None for v in y))
        self.assertIsNotNone(outs[1]["adaptation"])

    def test_report_labels_of_training_tools_are_refused(self):
        """report_labels may only describe prediction tools."""
        fold, s, tails, labels, events = sy.cohort()
        known = {e: y for e, y in labels.items() if e.split("/")[0] in fold["train"]}
        with self.assertRaises(ValueError):
            train.fit_and_forecast("matwi", 0, "A1", 0, "refit", fold, s, {u: tails[u] for u in fold["train"]}, known,
                                   events, epochs={"fusion": 1, "hmm": 1, "expert": 1, "joint": 1}, ceilings=sy.TINY,
                                   report_labels=known)


class Diagnostics(unittest.TestCase):
    def test_gradient_norms_are_recorded_finite_and_nonzero(self):
        """Every phase records per-epoch pre-clip gradient norms per trained module and the clipped fraction;
        trained modules receive non-vanishing gradients (vanishing/exploding-gradient check)."""
        (r, _), _ = fit()
        trained = {"fusion": ["fusion"], "hmm": ["hmm"], "expert": ["trunk", "heads"], "joint": ["hmm", "trunk", "heads"]}
        for phase, mods in trained.items():
            h = r["history"][phase]
            self.assertEqual(len(h["clipped_fraction"]), h["epochs_run"])
            for m in mods + ["total"]:
                vals = h["grad_norm"][m]
                self.assertEqual(len(vals), h["epochs_run"])
                self.assertTrue(all(np.isfinite(vals)) and all(v > 1e-8 for v in vals), (phase, m, vals))
        self.assertTrue(all(v == 0.0 for v in r["history"]["hmm"]["grad_norm"]["trunk"]))  # frozen in the hmm phase

    def test_device_conditions_equal_reference_on_cpu(self):
        """The device-aware condition embedding computes exactly what wp07_repair.inputs.Conditions computes."""
        from wp07_repair.inputs import Conditions

        src = [np.array([120, 0.05, 1.0, 1, 0, 0.0]), np.array([150, 0.04, 0.5, 0, 1, 0.0])]
        torch.manual_seed(0)
        a = Conditions(src)
        b = train.device_conditions(src)
        b.load_state_dict(a.state_dict())
        vals = src + [train.UNKNOWN_CONTEXT]
        self.assertTrue(torch.equal(a(vals), b(vals)))


class ConditionDropout(unittest.TestCase):
    def test_draw_is_deterministic_and_has_the_registered_rate(self):
        """A1c: the hide decision is a pure function of (seed, epoch, tool) with rate about p; p=0 never hides."""
        draws = [train.condition_hidden(0, e, f"Set{t:02d}", 0.3) for e in range(200) for t in range(1, 18)]
        self.assertAlmostEqual(np.mean(draws), 0.3, delta=0.03)
        self.assertEqual(draws, [train.condition_hidden(0, e, f"Set{t:02d}", 0.3) for e in range(200) for t in range(1, 18)])
        self.assertFalse(any(train.condition_hidden(0, e, "Set01", 0.0) for e in range(50)))

    def test_hidden_context_is_the_unknown_condition_encoding(self):
        """A1c: a hidden context equals Nonastreda's 'all unknown' context (speed/feed/depth NaN, material unknown)."""
        from wp07_repair.inputs import Conditions

        c = Conditions([np.array([120, 0.05, 1.0, 1, 0, 0.0]), np.array([150, 0.04, 0.5, 0, 1, 0.0])])
        nona = np.array([np.nan, np.nan, np.nan, 0.0, 0.0, 1.0])
        self.assertTrue(torch.equal(c([train.UNKNOWN_CONTEXT]), c([nona])))

    def test_a1c_is_matwi_only(self):
        """A1c is registered for MATWI only: no Nonastreda configuration, and the trainer refuses one."""
        self.assertFalse(any(c[0] == "nonastreda" and c[2] == "A1c" for c in jobs.configs()))
        self.assertEqual(train.arch_spec("A1c")[2]["datasets"], ["matwi"])
        with self.assertRaises(ValueError):
            fit("A1c", ds="nonastreda")

    def test_a1c_changes_training_only(self):
        """A1c trains (differs from A1) while forecasts still read real conditions (run completes, finite)."""
        (r_c, _), _ = fit("A1c")
        (r_a, _), _ = fit("A1")
        u = r_c["query_scope"][0]
        mc = np.array(r_c["predictions"][u]["physical/natural"]["mean"])
        ma = np.array(r_a["predictions"][u]["physical/natural"]["mean"])
        self.assertTrue(np.isfinite(mc).all())
        self.assertFalse(np.allclose(mc, ma))


class Adaptation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (cls.r, _), (cls.fold, cls.s, cls.events) = fit()

    def test_outputs_for_every_registered_shot(self):
        """Inner fits write zero-shot and bias/finetune/label_endpoint forecasts for k in configs shots."""
        u = self.r["query_scope"][0]
        a = self.r["adaptation"][u]
        n = len(a["ops"])
        self.assertEqual(len(a["zero"]), n)
        for k in train.P["adaptation"]["shots"]:
            rec = a[f"k{k}"]
            self.assertLessEqual(rec["support"], k)
            for m in ("bias", "finetune", "label_endpoint"):
                self.assertEqual(len(rec[m]), n)

    def test_only_labels_up_to_operation_k_are_used(self):
        """Adaptation reads no label after operation k: changing later labels of the tool changes nothing."""
        u = self.r["query_scope"][0]
        later = {f"{u}/p{i}": 1.0 for i in range(11, 17)}
        (r2, _), _ = fit(labels_override=later)
        for k in train.P["adaptation"]["shots"]:
            for m in ("bias", "finetune", "label_endpoint"):
                np.testing.assert_allclose(self.r["adaptation"][u][f"k{k}"][m], r2["adaptation"][u][f"k{k}"][m])

    def test_k_shot_boundary_is_exactly_operation_k(self):
        """For every shot k: changing only the label at operation k+1 leaves the k-shot adaptation unchanged, and
        changing the label at operation k changes it (so the boundary is exactly k, not merely 'before 11')."""
        u = self.r["query_scope"][0]
        base = self.r["adaptation"][u]
        for k in train.P["adaptation"]["shots"]:
            (after, _), _ = fit(labels_override={f"{u}/p{k + 1}": 1.0})
            (at, _), _ = fit(labels_override={f"{u}/p{k}": 1.0})
            for m in ("bias", "finetune", "label_endpoint"):
                np.testing.assert_allclose(base[f"k{k}"][m], after["adaptation"][u][f"k{k}"][m], err_msg=f"k={k} {m}")
            self.assertFalse(np.allclose(base[f"k{k}"]["label_endpoint"], at["adaptation"][u][f"k{k}"]["label_endpoint"]),
                             f"k={k}: the label at operation k was not used")

    def test_one_exact_label_reveals_the_lifetime(self):
        """The label-endpoint control is exact from k labels: this is why adaptation is target-exposed."""
        rows = [self.r]
        summ = fewshot.adaptation_summary(rows)["matwi"]["A1"]
        for k in train.P["adaptation"]["shots"]:
            self.assertAlmostEqual(summ[f"label_endpoint_k{k}"]["equal_tool_mae_s"], 0.0, places=6)
        self.assertGreater(summ["zero_shot"]["equal_tool_mae_s"], 0)

    def test_summary_scores_identical_points_for_every_method(self):
        """All methods are scored on the same pass ends (operation >= 13, positive label)."""
        u = self.r["query_scope"][0]
        a = self.r["adaptation"][u]
        y = self.r["predictions"][u]["physical/natural"]["y"]
        keep = [i for i, (op, v) in enumerate(zip(a["ops"], y)) if op >= 13 and v and v > 0]
        expect = float(np.mean([abs(a["zero"][i] - y[i]) for i in keep]))
        got = fewshot.adaptation_summary([self.r])["matwi"]["A1"]["zero_shot"]["equal_tool_mae_s"]
        self.assertAlmostEqual(got, expect)


class Studies(unittest.TestCase):
    CK = [f"Set{i:02d}" for i in range(1, 12)]
    RVS = [f"Set{i:02d}" for i in range(12, 18)]

    def test_cross_split_never_sees_the_target_and_is_nested(self):
        """Cross-tool few-shot: the target is never fit or monitor; k=0 has no RVS304 tool; fit sets are nested
        in k and the monitor is the same CK45 tool for every k."""
        for t in self.RVS:
            sps = [fewshot.cross_split(t, self.CK, self.RVS, k) for k in range(4)]
            self.assertFalse(set(sps[0]["fit"]) & set(self.RVS))
            for k, sp in enumerate(sps):
                self.assertNotIn(t, sp["fit"] + sp["monitor"])
                self.assertEqual(sp["predict"], [t])
                self.assertEqual(sp["monitor"], sps[0]["monitor"])
                self.assertIn(sp["monitor"][0], self.CK)
                self.assertEqual(len(set(sp["fit"]) & set(self.RVS)), k)
                self.assertEqual(sp["sealed"], bool(train.P.get("seal_test", True)))
                if k:
                    self.assertLess(set(sps[k - 1]["fit"]), set(sp["fit"]))

    def test_curve_split_is_nested_and_disjoint_from_test(self):
        """Learning curve: fit sets nested in n, monitor fixed, test tools never in training."""
        train_ = [f"T{i}" for i in range(1, 9)]
        test = ["T9", "T10"]
        sps = [fewshot.curve_split(0, train_, test, n) for n in (2, 4, 7)]
        for a, b in zip(sps, sps[1:]):
            self.assertLess(set(a["fit"]), set(b["fit"]))
        for sp in sps:
            self.assertEqual(sp["monitor"], sps[0]["monitor"])
            self.assertFalse(set(sp["fit"] + sp["monitor"]) & set(test))
        with self.assertRaises(ValueError):
            fewshot.curve_split(0, train_, test, 8)

    def test_registered_tasks_on_the_release(self):
        """Nonastreda-first run: 10 leave-one-tool-out folds x 3 curve sizes = 30 study fits (v7: 5 x 3 = 15); the MATWI cross-material study
        (6 RVS304 targets x 4 shots, Set17 counted as RVS304) joins when matwi is in run_datasets."""
        ck, rvs = fewshot.groups()
        self.assertEqual((len(ck), len(rvs)), (11, 6))
        self.assertIn("Set17", rvs)
        self.assertEqual(len(fewshot.tasks()), 3 * len(fewshot.P["outer_folds"]))  # 3 curve sizes per outer fold
        self.assertEqual(len(fewshot.P["outer_folds"]), 10)  # v8: leave-one-tool-out (IT-004/IT-005)
        self.assertTrue(all(t.startswith("curve/") for t in fewshot.tasks()))
        with mock.patch.dict(fewshot.P, {"run_datasets": ["nonastreda", "matwi"]}):
            self.assertEqual(len(fewshot.tasks()), 3 * len(fewshot.P["outer_folds"]) + 24)  # + 6 targets x 4 shots

    def test_study_fit_is_sealed_and_loads_no_target_label(self):
        """A study fit forecasts its target without labels; its training labels exclude the target tool."""
        fold, s, tails, labels, events = sy.cohort()
        target = fold["test"][0]
        sp = dict(fit=fold["train"][:-1], monitor=fold["train"][-1:], predict=[target], sealed=True)
        seen = sp["fit"] + sp["monitor"]
        known = {e: y for e, y in labels.items() if e.split("/")[0] in seen}
        self.assertFalse(any(e.startswith(target + "/") for e in known))
        r, _ = fit_and("matwi", "A1", dict(train=seen), s, {u: tails[u] for u in seen}, known, events, sp)
        self.assertEqual(r["query_scope"], [target])
        self.assertFalse(any("y" in v for vs in r["predictions"].values() for v in vs.values()))
        self.assertIsNone(r["adaptation"])

    def test_study_summary_uses_controls_from_the_same_fit_tools(self):
        """Study scoring: elapsed-life control uses the mean lifetime of that fit's own training tools."""
        rows = [dict(task="cross/X/k0", dataset="matwi", fit_scope=["A", "B"],
                     predictions={"X": {"physical/natural": dict(events=["e1", "e2"], tau_s=[100.0, 200.0],
                                                                 mean=[900.0, 800.0])}})]
        tails = {"A": {"endpoint_s": 1000.0}, "B": {"endpoint_s": 2000.0}, "X": {"endpoint_s": 1200.0}}
        out = fewshot.study_summary(rows, lambda ds: ({"e1": 1100.0, "e2": 1000.0}, tails))
        self.assertAlmostEqual(out["cross"]["k0"]["model"]["equal_tool_mae_s"], 200.0)
        self.assertAlmostEqual(out["cross"]["k0"]["elapsed_life"]["equal_tool_mae_s"], 300.0)


class Planning(unittest.TestCase):
    def test_plan_covers_every_configuration_and_study_once(self):
        """The array plan contains each of the 25 Nonastreda configurations (A0, A1, A1r, A1rw, A2 x 5 folds;
        A1rw registered 2026-12-07, IT-002) and 15 study fits exactly once."""
        with tempfile.TemporaryDirectory() as d, mock.patch.object(jobs, "JOBS", Path(d)), \
                mock.patch.object(jobs, "PILOT", Path(d) / "none.json"):
            cs, st = jobs.configs(), jobs.study_tasks()
            n = len(cs) + -(-len(st) // 4)
            p = jobs.plan(4, 3.0, n, "plan-t.json", cs, st)
            entries = [tuple(e) for el in p["elements"] for e in el]
            self.assertEqual(sorted(e for e in entries if e[0] != "study"), sorted(cs))
            self.assertEqual(sorted(e[1] for e in entries if e[0] == "study"), sorted(st))
            self.assertEqual(len(p["elements"]), n)
            # 100 = 10 Nonastreda architectures x 10 leave-one-tool-out folds (A1rwT, A1rwTC: IT-002; A1rwC, A1rwCL:
            # IT-003; A1rwW: IT-004, 2026-12-09); 30 = learning-curve study: 10 folds x 3 sizes
            self.assertEqual((p["configurations"], p["study_tasks"]), (110, 30))  # + A1rwWF (IT-005)
            self.assertEqual(sum(c[2] == "A1rw" for c in cs), 10)
            self.assertEqual(sum(c[2] == "A1rwT" for c in cs), 10)
            self.assertEqual(sum(c[2] == "A1rwTC" for c in cs), 10)
            self.assertEqual(sum(c[2] == "A1rwC" for c in cs), 10)
            self.assertEqual(sum(c[2] == "A1rwCL" for c in cs), 10)
            self.assertEqual(sum(c[2] == "A1rwW" for c in cs), 10)
            self.assertEqual(sum(c[2] == "A1rwWF" for c in cs), 10)
            json.loads((Path(d) / "plan-t.json").read_text())


if __name__ == "__main__":
    unittest.main()
