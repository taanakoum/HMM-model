"""IT-006: maintenance-log text is causal, label-free, identifier-free and keeps the reviewed force grammar."""

import unittest

import numpy as np

from wp09 import maintenance_log as ML


def stream(n=10, tool="T9"):
    ev = []
    for i in range(1, n + 1):
        ev.append(dict(event_id=f"{tool}R{1 + (i - 1) // 4}B{1 + (i - 1) % 4}/end", kind="pass_end", operation=i,
                       tau_s=97.0 * i))
        ev.append(dict(event_id=f"{tool}R{1 + (i - 1) // 4}B{1 + (i - 1) % 4}/image", kind="inspection",
                       operation=i, tau_s=97.0 * i))
    return ev


def photos_for(ev, seed=0):
    rng = np.random.default_rng(seed)
    return {e["event_id"].split("/")[0]: rng.uniform(0.05, 0.9, len(ML.STATS)) for e in ev if e["kind"] == "pass_end"}


FORCE = "Measured trailing-window force RMS: Fx from 100 to below 1000 N, Fy from 10 to below 100 N."


class MaintenanceLog(unittest.TestCase):
    def setUp(self):
        self.ev = stream()
        self.force = {e["event_id"]: FORCE for e in self.ev if e["kind"] == "pass_end"}
        self.photos = photos_for(self.ev)

    def test_entry_uses_only_photos_released_before_its_pass_end(self):
        for style in ML.STYLES:
            base = ML.tool_logs(self.ev, self.force, self.photos, style=style)
            passes = [e["event_id"] for e in self.ev if e["kind"] == "pass_end"]
            for i, pid in enumerate(passes):
                changed = dict(self.photos)
                for later in passes[i:]:  # this pass's own photos and every later pass's
                    changed[later.split("/")[0]] = np.full(len(ML.STATS), 0.99)
                self.assertEqual(ML.tool_logs(self.ev, self.force, changed, style=style)[pid], base[pid])
            if len(passes) > 6:  # an earlier pass's photos do reach later entries
                changed = dict(self.photos)
                changed[passes[5].split("/")[0]] = np.full(len(ML.STATS), 0.99)
                self.assertNotEqual(ML.tool_logs(self.ev, self.force, changed, style=style)[passes[6]], base[passes[6]])

    def test_photo_is_released_by_its_inspection_not_its_pass_end(self):
        no_photo = [e for e in self.ev if e["event_id"] != "T9R1B3/image"]
        a = ML.tool_logs(self.ev, self.force, self.photos)
        b = ML.tool_logs(no_photo, self.force, self.photos)
        self.assertNotEqual(a["T9R1B4/end"], b["T9R1B4/end"])  # pass 3's photo never released in b

    def test_no_identifier_label_or_wear_word(self):
        for style in ML.STYLES:
            for t in ML.tool_logs(self.ev, self.force, self.photos, style=style).values():
                low = t.lower()
                self.assertFalse(any(w in low for w in ML.FORBIDDEN), t)
                self.assertNotIn("t9", low)  # no tool identifier
                self.assertNotRegex(t, r"R\dB\d")  # no run/block identifier

    def test_force_sentence_first_and_text_quality_grammar_kept(self):
        from wp07_repair.features import text_quality
        logs = ML.tool_logs(self.ev, self.force, self.photos)
        t = next(iter(logs.values()))
        self.assertTrue(t.startswith(FORCE))
        self.assertEqual(text_quality(t, np.array([True, True, False]), 80), text_quality(FORCE, np.array([True, True, False]), 80))

    def test_only_passes_with_a_force_report_get_a_log(self):
        force = {k: v for i, (k, v) in enumerate(self.force.items()) if i % 3}
        self.assertEqual(set(ML.tool_logs(self.ev, force, self.photos)), set(force))

    def test_without_photos_the_log_has_force_and_usage_only(self):
        t = ML.tool_logs(self.ev, self.force, None)["T9R2B1/end"]
        self.assertIn("Maintenance log: pass 5, cumulative cutting time 485 s.", t)
        self.assertNotIn("Chips", t)

    def test_first_entries_say_the_reference_is_not_complete(self):
        logs = ML.tool_logs(self.ev, self.force, self.photos)
        self.assertIn("No chip or workpiece photo logged yet.", logs["T9R1B1/end"])
        self.assertIn("versus the first passes", logs["T9R3B2/end"])

    def test_deterministic(self):
        self.assertEqual(ML.tool_logs(self.ev, self.force, self.photos), ML.tool_logs(self.ev, self.force, self.photos))


class RewriteStage(unittest.TestCase):
    """The extraction stage: reports must equal the reviewed force sentences before being replaced; the manifest is
    re-pinned; a mismatch aborts."""

    def run_stage(self, tamper=False):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest import mock

        import torch

        from wp06.multimodal_features import report_text
        from wp09 import paths

        ev = stream(6)
        ids = [e["event_id"] for e in ev if e["kind"] == "pass_end"]
        absolute = np.full((len(ids), 3, 8), 1.0)
        absolute[:, :, 1] = np.log(150.0)
        series = SimpleNamespace(ids=np.array(ids), absolute=absolute, force_hash=np.array(["h"] * len(ids)))
        reports = {e: report_text(absolute[i, :, 1]) for i, e in enumerate(ids)}
        if tamper:
            reports[ids[0]] = "something else"
        with tempfile.TemporaryDirectory() as d:
            mm = Path(d) / "mm"
            (mm / "features").mkdir(parents=True)
            (mm / "features/manifest.json").write_text(json.dumps(dict(tools={"matwi": {"T9": {"reports": reports}}},
                                                                       text_sha256="x", phrases=0)))
            with mock.patch.object(paths, "MULTIMODAL", mm), \
                    mock.patch.object(paths, "descriptor_cache", lambda: Path(d)), \
                    mock.patch.object(paths, "canonical_all", lambda ds: {"T9": ev}), \
                    mock.patch("wp02.data.load_series", lambda c, units: {"T9": series}), \
                    mock.patch("wp04.encoders.load_encoder", lambda kind: (None, None)), \
                    mock.patch("wp04.encoders.text_tokens",
                               lambda e, t, s: (torch.zeros(len(s), 1, 1024), torch.full((len(s),), 60))):
                out = ML.rewrite_reports(config=dict(enabled=True, style="numbers"))
                return out, ids

    def test_reports_become_logs_and_manifest_is_repinned(self):
        out, ids = self.run_stage()
        rep = out["tools"]["matwi"]["T9"]["reports"]
        self.assertEqual(set(rep), set(ids))
        self.assertTrue(all("Maintenance log: pass" in t for t in rep.values()))
        self.assertEqual(out["maintenance_log"]["version"], ML.VERSION)
        self.assertNotEqual(out["text_sha256"], "x")

    def test_mismatched_reports_abort(self):
        with self.assertRaises(ValueError):
            self.run_stage(tamper=True)


if __name__ == "__main__":
    unittest.main()
