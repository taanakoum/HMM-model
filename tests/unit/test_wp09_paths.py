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
        import json
        for name, (path, digest) in paths.LABEL_OVERLAY.items():
            from wp01.acquire import sha
            self.assertEqual(sha(path), digest)
            got = self.rel.read(name)
            self.assertEqual(got, json.loads(path.read_bytes())["content"])
            base = paths._RELEASE_READ(self.rel, name)
            self.assertEqual([r["event_id"] for r in got["landmarks"]], [r["event_id"] for r in base["landmarks"]])
            self.assertNotEqual(got, base)  # it really is a different label definition

    def test_other_release_files_are_untouched(self):
        for name in ("nonastreda/folds.json", "nonastreda/non-gap-v1/inputs.json", "matwi/matwi-inclusive-ns-v1/targets.json"):
            self.assertEqual(self.rel.read(name), paths._RELEASE_READ(self.rel, name))

    def test_rejects_a_changed_label_file(self):
        import shutil
        import tempfile
        from pathlib import Path
        name, (path, digest) = next(iter(paths.LABEL_OVERLAY.items()))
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
        for name in paths.LABEL_OVERLAY:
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
        name = next(iter(paths.LABEL_OVERLAY))
        t = self.rel.read(name)
        self.assertTrue(all(x["target_kind"] == "time_to_wear_threshold" for x in t["tails"]))


if __name__ == "__main__":
    unittest.main()
