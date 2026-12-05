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


if __name__ == "__main__":
    unittest.main()
