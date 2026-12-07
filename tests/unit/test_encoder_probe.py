"""RCA IT-008: helpers of the frozen-encoder probe (wp09.encoder_probe): pooling of valid Mantis embeddings, PCA fitted
on the given tools only."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from wp09 import encoder_probe


class EncoderProbe(unittest.TestCase):
    def test_pooling_uses_valid_entries_only_and_marks_missing_events(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "features").mkdir()
            tokens = np.zeros((2, 3, 4, 256), np.float32)
            tokens[0, :, :2] = 1.0
            tokens[0, :, 2:] = 1e6  # masked out: must not count
            masks = np.zeros((2, 3, 4), bool)
            masks[0, :, :2] = True
            masks[1, 1] = True
            np.savez(Path(d) / "features/ds-T1.npz", ids=np.array(["a", "b"]), tokens=tokens, masks=masks)
            with mock.patch.object(encoder_probe.paths, "MANTIS", Path(d)):
                rows = encoder_probe.mantis_rows("ds", "T1", ["a", "b", "c"])
        self.assertEqual(rows.shape, (3, 768))
        np.testing.assert_array_equal(rows[0], np.ones(768))
        self.assertTrue(np.isnan(rows[1, :256]).all() and (rows[1, 256:512] == 0).all())
        self.assertTrue(np.isnan(rows[2]).all())

    def test_pca_is_fitted_on_the_given_blocks_only(self):
        g = np.random.default_rng(0)
        fit = [g.normal(size=(20, 6)) * [5, 1, 1, 1, 1, 1] for _ in range(3)]
        other = g.normal(size=(5, 6)) * 1000  # a foreign tool must not change the fitted axes
        a = encoder_probe.pca(fit, 2)
        b = encoder_probe.pca(fit, 2)
        probe = g.normal(size=(4, 6))
        np.testing.assert_array_equal(a(probe), b(probe))
        one = encoder_probe.pca(fit, 1)
        axis = one(np.eye(6)) - one(np.zeros((1, 6)))  # projection differences = the fitted unit axis
        self.assertGreater(abs(axis[0, 0]), 0.9)  # first axis = the high-variance coordinate
        missing = np.vstack((probe[:1], np.full((1, 6), np.nan)))
        out = a(missing)
        self.assertTrue(np.isfinite(out[0]).all() and np.isnan(out[1]).all())
        self.assertFalse(np.allclose(encoder_probe.pca(fit + [other], 2)(probe), a(probe)))


if __name__ == "__main__":
    unittest.main()
