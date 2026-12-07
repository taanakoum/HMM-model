"""RCA IT-013 (VLT-HMM M1b): helpers of the synthetic-log embedding and §46.5 diagnostics (wp10.text.embed,
wp10.text.diagnostics): causal as-of join, AUC, tool-balanced ridge fitted on the given tools only, batching."""
import unittest

import numpy as np

from wp10.text import diagnostics as D
from wp10.text import embed


def ent(event, written):
    return dict(event_id=f"e{event}", written_at_event_id=f"e{written}", segments=[dict(tag="process", text=str(event))])


class Diagnostics(unittest.TestCase):
    def test_as_of_uses_only_entries_written_at_or_before_each_position(self):
        ids = [f"e{i}" for i in range(6)]
        entries = [ent(0, 0), ent(1, 3), ent(2, 2), ent(4, 4)]  # entry of event 1 is written late, at 3
        got = [x["event_id"] if x else None for x in D.as_of(ids, entries)]
        self.assertEqual(got, ["e0", "e0", "e2", "e1", "e4", "e4"])  # at 3 the newest write is the late entry of e1

    def test_auc(self):
        self.assertEqual(D.auc([3, 1, 2], [1, 0, 0]), 1.0)
        self.assertEqual(D.auc([1, 2, 3], [1, 0, 0]), 0.0)
        self.assertEqual(D.auc([1, 1], [1, 0]), 0.5)
        self.assertIsNone(D.auc([1, 2], [0, 0]))

    def test_ridge_is_tool_balanced_and_ignores_other_tools(self):
        g = np.random.default_rng(0)
        a = g.normal(size=(200, 1))
        b = g.normal(size=(5, 1))
        fit = D.ridge([a, b], [2 * a[:, 0], 2 * b[:, 0] + 10], penalty=1e-6)
        # equal tool weights: intercept halfway between the tools' offsets despite 200 vs 5 rows
        mid = np.full((1, 1), (a.mean() + b.mean()) / 2)  # tool-balanced feature mean
        self.assertAlmostEqual(float(fit(mid)[0]), a.mean() + b.mean() + 5.0, places=6)  # pooled rows would give ~0.2
        other = D.ridge([a, b, g.normal(size=(50, 1)) * 100], [2 * a[:, 0], 2 * b[:, 0] + 10, np.zeros(50)])
        self.assertFalse(np.allclose(fit(a[:3]), other(a[:3])))
        self.assertTrue(np.isfinite(fit(np.full((1, 1), np.nan))).all())  # missing row -> intercept

    def test_ridge_multi_output_matches_per_column(self):
        """RCA IT-014 regression: a (N, m) target must equal m single-output fits (IT-013 crashed on broadcasting)."""
        g = np.random.default_rng(1)
        blocks = [g.normal(size=(30, 2)), g.normal(size=(12, 2))]
        targets = [np.column_stack((b @ [1.0, -2.0], b @ [0.5, 3.0] + 1)) for b in blocks]
        multi = D.ridge(blocks, targets)
        probe = g.normal(size=(4, 2))
        got = multi(probe)
        self.assertEqual(got.shape, (4, 2))
        for j in range(2):
            single = D.ridge(blocks, [t[:, j] for t in targets])
            np.testing.assert_allclose(got[:, j], single(probe), rtol=1e-10, atol=1e-10)

    def test_embed_batches_and_empty(self):
        calls = []

        def encode(batch):
            calls.append(len(batch))
            return np.ones((len(batch), 1024))
        out = embed.embed_strings([str(i) for i in range(19)], encode)
        self.assertEqual(out.shape, (19, 1024))
        self.assertEqual(calls, [8, 8, 3])
        self.assertEqual(embed.embed_strings([], encode).shape, (0, 1024))


if __name__ == "__main__":
    unittest.main()
