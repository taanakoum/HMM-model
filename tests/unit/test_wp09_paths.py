"""Every rebinding made by wp09.paths.use_all_tool_caches is explicit and points at WP09 caches."""

import unittest

from wp09 import paths


class Rebinding(unittest.TestCase):
    def test_training_rebinding(self):
        cache = paths.use_all_tool_caches()
        import wp06.multimodal_features as mf
        import wp06.real_development as rd
        import wp06.train_multimodal_history as tmh
        import wp07_repair.inputs as ri

        self.assertEqual(cache, paths.descriptor_cache())
        self.assertIs(mf.OUT, paths.MULTIMODAL)
        self.assertIs(tmh.OUT, paths.MULTIMODAL)
        self.assertIs(ri.MM, paths.MULTIMODAL)
        self.assertIs(ri.OUT, paths.MANTIS)
        self.assertIs(mf.canonical, paths.canonical_all)
        self.assertIs(tmh.canonical, paths.canonical_all)
        self.assertEqual(mf.CACHE, cache)
        self.assertEqual(rd.CACHE, cache)
        # wp07_repair.inputs derives ROOT from OUT.parents[1]: folder depth must be preserved
        self.assertEqual(paths.MANTIS.parents[1], paths.ROOT)
        self.assertEqual(paths.MULTIMODAL.parents[1], paths.ROOT)

    def test_canonical_all_covers_every_tool_in_order(self):
        for ds in ("nonastreda", "matwi"):
            c = paths.canonical_all(ds)
            self.assertEqual(sorted(c), paths.all_units(ds))
            for events in c.values():
                ops = [e["operation"] for e in events]
                self.assertEqual(ops, sorted(ops))


class LabelOverlay(unittest.TestCase):
    """configs/wp09.json label_set: only the listed targets file is replaced, pinned by SHA-256, row-aligned."""

    def setUp(self):
        if not paths.LABEL_OVERLAY:
            self.skipTest("no label_set configured (release labels in use)")
        from wp02.data import Release
        self.rel = Release()

    def test_serves_the_pinned_file_with_release_rows(self):
        """Pinned file served; label rows = the input events in force; every release row kept, in release order
        (IT-001 extends the inputs, so rows may be added after a tool's release events, never removed)."""
        import json
        from wp01.acquire import sha
        for name, (path, digest) in paths.LABEL_OVERLAY.items():
            self.assertEqual(sha(path), digest)
            got = self.rel.read(name)
            self.assertEqual(got, json.loads(path.read_bytes())["content"])
            base = paths._RELEASE_READ(self.rel, name)
            self.assertNotEqual(got, base)  # really a different file
            if name.endswith("targets.json"):
                inputs = self.rel.read(name.rsplit("/", 1)[0] + "/inputs.json")
                rows = [r["event_id"] for r in got["landmarks"]]
                self.assertEqual(rows, [e["event_id"] for e in inputs])
                release_rows = [r["event_id"] for r in base["landmarks"]]
                pos = {e: i for i, e in enumerate(rows)}
                self.assertTrue(all(e in pos for e in release_rows))
                self.assertEqual([pos[e] for e in release_rows], sorted(pos[e] for e in release_rows))

    def test_other_release_files_are_untouched(self):
        for name in ("nonastreda/native-source-index.json", "nonastreda/physical-context.json",
                     "matwi/matwi-inclusive-ns-v1/targets.json", "matwi/matwi-inclusive-ns-v1/inputs.json"):
            self.assertNotIn(name, paths.RELEASE_OVERLAY)
            self.assertEqual(self.rel.read(name), paths._RELEASE_READ(self.rel, name))

    def test_folds_overlay_is_leave_one_tool_out_and_checked(self):
        # IT-004 (owner, Q-009): nonastreda folds come from the pinned leave-one-tool-out file; MATWI keeps the release
        self.assertEqual(self.rel.read("matwi/folds.json"), paths._RELEASE_READ(self.rel, "matwi/folds.json"))
        name = "nonastreda/folds.json"
        self.assertIn(name, paths.RELEASE_OVERLAY)
        folds, release = self.rel.read(name), paths._RELEASE_READ(self.rel, name)
        tools = sorted(u for f in release for u in f["test"])
        self.assertEqual([f["test"] for f in folds], [[u] for u in [f["test"][0] for f in folds]])
        self.assertEqual(sorted(f["test"][0] for f in folds), tools)
        bad = [dict(f) for f in folds]
        bad[0] = dict(bad[0], test=[], train=tools)  # a tool never tested
        with self.assertRaises(ValueError):
            paths.check_folds(bad, release, "bad")
        bad = [dict(f) for f in folds]
        bad[1] = dict(bad[1], inner=bad[1]["inner"][:3])  # 3 inner rotations
        with self.assertRaises(ValueError):
            paths.check_folds(bad, release, "bad")
        bad = [dict(f) for f in folds]
        bad[2] = dict(bad[2], inner=[dict(r, validation=bad[2]["test"]) for r in bad[2]["inner"]])  # test tool validated
        with self.assertRaises(ValueError):
            paths.check_folds(bad, release, "bad")

    def test_overlay_may_only_replace_inputs_and_targets(self):
        self.assertTrue(all(n.rsplit("/", 1)[1] in paths.OVERLAY_FILES for n in paths.RELEASE_OVERLAY))

    def test_inputs_overlay_keeps_every_release_event_and_only_adds_later_ones(self):
        for name in [n for n in paths.RELEASE_OVERLAY if n.endswith("inputs.json")]:
            got, base = self.rel.read(name), paths._RELEASE_READ(self.rel, name)
            mine = {e["event_id"]: e for e in got}
            self.assertTrue(all(mine[e["event_id"]] == e for e in base))  # byte-identical release events
            for u in {e["tool"] for e in base}:
                b = [e for e in base if e["tool"] == u]
                g = [e for e in got if e["tool"] == u]
                self.assertEqual(g[:len(b)], b)  # release prefix unchanged, in order
                extra = g[len(b):]
                self.assertTrue(all(e["tau_s"] >= b[-1]["tau_s"] for e in extra))
                self.assertTrue(all(x["operation"] <= y["operation"] and x["tau_s"] <= y["tau_s"] for x, y in zip(g, g[1:])))
                # every added photo follows its own pass end (causal order: the photo is taken after the pass)
                for e in extra:
                    if e["kind"] == "inspection":
                        i = g.index(e)
                        self.assertEqual(g[i - 1]["event_id"].split("/")[0], e["event_id"].split("/")[0])

    def test_inputs_overlay_rejects_a_changed_release_event(self):
        import json
        import tempfile
        from pathlib import Path
        from wp01.acquire import sha
        name = next((n for n in paths.RELEASE_OVERLAY if n.endswith("inputs.json")), None)
        if name is None:
            self.skipTest("no inputs overlay")
        path, _ = paths.RELEASE_OVERLAY[name]
        content = json.loads(path.read_bytes())
        content["content"][1]["tau_s"] += 1.0  # tamper with a release event, then pin the tampered file
        saved = dict(paths.RELEASE_OVERLAY)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "inputs.json"
            bad.write_text(json.dumps(content))
            try:
                paths.RELEASE_OVERLAY[name] = (bad, sha(bad))
                with self.assertRaises(ValueError):
                    self.rel.read(name)
            finally:
                paths.RELEASE_OVERLAY.clear()
                paths.RELEASE_OVERLAY.update(saved)

    def test_rejects_a_changed_label_file(self):
        import shutil
        import tempfile
        from pathlib import Path
        name = next(n for n in paths.LABEL_OVERLAY if n.endswith("targets.json"))
        path, digest = paths.LABEL_OVERLAY[name]
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "t.json"
            shutil.copy(path, bad)
            bad.write_bytes(bad.read_bytes().replace(b'"rul_valid": true', b'"rul_valid": false', 1))
            saved = dict(paths.LABEL_OVERLAY)
            try:
                paths.LABEL_OVERLAY[name] = (bad, digest)
                with self.assertRaises(ValueError):
                    self.rel.read(name)
            finally:
                paths.LABEL_OVERLAY.clear()
                paths.LABEL_OVERLAY.update(saved)

    def test_labels_are_endpoint_minus_time_on_pass_ends_only(self):
        for name in [n for n in paths.LABEL_OVERLAY if n.endswith("targets.json")]:
            ds, clock = name.split("/")[:2]
            t = self.rel.read(name)
            ev = {e["event_id"]: e for e in self.rel.read(f"{ds}/{clock}/inputs.json")}
            end = {x["tool"]: x["endpoint_s"] for x in t["tails"]}
            self.assertTrue(all(x["endpoint_kind"] == "exact" for x in t["tails"]))
            for r in t["landmarks"]:
                e = ev[r["event_id"]]
                self.assertEqual(r["rul_valid"], e["kind"] == "pass_end" and e["tau_s"] < end[e["tool"]])
                self.assertAlmostEqual(r["rul_s"], max(end[e["tool"]] - e["tau_s"], 0.0), places=6)

    def test_training_sees_the_label_set_endpoints(self):
        # wp09.train.load_outer reads tails/labels through Release: endpoints must be the label set's
        name = next(n for n in paths.LABEL_OVERLAY if n.endswith("targets.json"))
        t = self.rel.read(name)
        self.assertTrue(all(x["target_kind"] == "time_to_wear_threshold" for x in t["tails"]))


if __name__ == "__main__":
    unittest.main()
