"""RCA IT-015 (VLT-HMM M2, spec §39.2): T1 PatchTST and T0x MantisCross encoders, raw windows, fusion integration."""
import unittest

import numpy as np
import torch

from wp09.reference import make_fusion, pack_for
from wp10.temporal import encoders, windows


def batch(n=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(n, 3, windows.LENGTH, generator=g) * 50 + 100
    length = torch.tensor([windows.LENGTH, 6000, 512, 0][:n])
    axes = torch.ones(n, 3, dtype=torch.bool)
    return raw, length, axes


class PatchTSTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.enc = encoders.PatchTST().eval()

    def test_shapes_patch_count_and_bins(self):
        raw, length, axes = batch()
        out, mask = self.enc(raw, length, axes)
        self.assertEqual(self.enc.n_patch, 31)
        self.assertEqual(tuple(out.shape), (4, 3, 4, 256))
        self.assertEqual(tuple(mask.shape), (4, 3, 4))
        self.assertTrue(mask[0].all())
        self.assertFalse(mask[3].any())                     # empty window: no valid cell
        self.assertTrue(mask[2, :, -1].all() and not mask[2, :, :-1].any())  # 512 samples: last bin only
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue((out[3] == 0).all())

    def test_padding_and_missing_axes_cannot_influence_outputs(self):
        raw, length, axes = batch()
        axes[1, 2] = False
        out, mask = self.enc(raw, length, axes)
        raw2 = raw.clone()
        raw2[1, :, : windows.LENGTH - 6000] = 1e6   # front padding of event 1
        raw2[1, 2] = -1e6                            # its missing axis
        out2, mask2 = self.enc(raw2, length, axes)
        torch.testing.assert_close(out, out2)
        self.assertFalse(mask[1, 2].any())
        self.assertTrue((out[1, 2] == 0).all())

    def test_constant_signal_and_missing_everything_are_finite(self):
        raw = torch.full((2, 3, windows.LENGTH), 7.0)
        out, _ = self.enc(raw, torch.tensor([windows.LENGTH, windows.LENGTH]), torch.tensor([[1, 1, 1], [0, 0, 0]]).bool())
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue((out[1] == 0).all())

    def test_normalization_uses_given_tools_only_and_valid_samples(self):
        a = (torch.full((2, 3, windows.LENGTH), 10.0), torch.tensor([windows.LENGTH, 100]), torch.ones(2, 3).bool())
        b = (torch.full((1, 3, windows.LENGTH), 30.0), torch.tensor([windows.LENGTH]), torch.ones(1, 3).bool())
        a[0][1, :, : windows.LENGTH - 100] = 1e5      # padding of a short window must not count
        self.enc.fit_normalization({"A": a, "B": b}, ["A", "B"])
        torch.testing.assert_close(self.enc.mean, torch.full((3,), 20.0))  # tool-balanced: (10 + 30) / 2
        with self.assertRaises(ValueError):
            self.enc.fit_normalization({"A": a}, ["A", "B"])

    def test_cross_channel_flag(self):
        self.assertIsNone(encoders.PatchTST(cross=False).cross)
        raw, length, axes = batch(2)
        torch.manual_seed(1)
        nc = encoders.PatchTST(cross=False).eval()
        out, _ = nc(raw, length, axes)
        raw2 = raw.clone()
        raw2[:, 1] += 500.0                          # change another channel: no effect without cross attention
        out2, _ = nc(raw2, length, axes)
        torch.testing.assert_close(out[:, 0], out2[:, 0])
        out3, _ = self.enc(raw, length, axes)
        out4, _ = self.enc(raw2, length, axes)
        self.assertFalse(torch.allclose(out3[:, 0], out4[:, 0]))  # with cross attention it does

    def test_gradients_reach_the_encoder(self):
        enc = encoders.PatchTST().train()
        raw, length, axes = batch(2)
        out, _ = enc(raw, length, axes)
        out.sum().backward()
        self.assertTrue(all(p.grad is not None for p in enc.embed.parameters()))


class BatchInvariance(unittest.TestCase):
    def test_event_features_do_not_depend_on_how_many_events_are_encoded(self):
        """RCA IT-018 regression: prefix and full-stream encodings of the same events are bitwise identical."""
        torch.manual_seed(0)
        fusion = make_fusion("F1", {"temporal": "patchtst", "cross_channel": True}).eval()
        g = torch.Generator().manual_seed(3)
        n = 20

        def b_for(k):
            raw = torch.randn(1, n, 3, windows.LENGTH, generator=g.manual_seed(3)) * 40 + 80
            mask = torch.ones(1, n, 3, 4, dtype=torch.bool)
            return dict(x={"F": torch.zeros(1, n, 3, 4, 256)}, mask={"F": mask},
                        valid=torch.arange(n)[None] < k, raw=raw, raw_len=torch.full((1, n), windows.LENGTH),
                        axes=torch.ones(1, n, 3, dtype=torch.bool))
        with torch.no_grad():
            full, _ = fusion.force_inputs(b_for(n))
            for k in (1, 3, 17):
                pre, _ = fusion.force_inputs(b_for(k))
                self.assertTrue(torch.equal(pre[0, :k], full[0, :k]))
                self.assertTrue((pre[0, k:] == 0).all())

    def test_chunked_matches_direct_call_and_pads(self):
        calls = []

        def fn(a, b):
            calls.append(a.shape[0])
            return a * 2, b
        a, b = torch.arange(35.0)[:, None], torch.ones(35, 1, dtype=torch.bool)
        f, m = encoders.chunked(fn, a, b)
        torch.testing.assert_close(f, a * 2)
        self.assertEqual(calls, [16, 16, 16])


class Misc(unittest.TestCase):
    def test_window_is_the_trailing_causal_segment_front_padded(self):
        x = np.arange(30000 * 3, dtype=float).reshape(30000, 3)
        w, n = windows.window(x, 1000, 20000)
        self.assertEqual(n, windows.LENGTH)
        np.testing.assert_array_equal(w[:, -1], x[19999])
        np.testing.assert_array_equal(w[:, 0], x[20000 - windows.LENGTH])
        w, n = windows.window(x, 1000, 3000)
        self.assertEqual(n, 2000)
        self.assertTrue((w[:, : windows.LENGTH - 2000] == 0).all())
        np.testing.assert_array_equal(w[:, -2000], x[1000])

    def test_mantis_cross_starts_as_identity_and_respects_masks(self):
        m = encoders.MantisCross().eval()
        x = torch.randn(2, 3, 4, 256)
        mask = torch.ones(2, 3, 4, dtype=torch.bool)
        mask[1, 0] = False
        y, ym = m(x, mask)
        torch.testing.assert_close(y, x * mask[..., None])
        self.assertTrue(torch.equal(ym, mask))

    def test_fusion_factory_and_packer(self):
        t1 = make_fusion("F1", {"temporal": "patchtst", "cross_channel": True})
        self.assertIsInstance(t1.temporal, encoders.PatchTST)
        self.assertTrue(t1.uses_raw_force)
        self.assertEqual(pack_for(t1).func, encoders.pack_raw)
        x = make_fusion("F1", {"temporal": "mantis_cross"})
        self.assertFalse(x.uses_raw_force)
        plain = make_fusion("F1", {})
        self.assertFalse(hasattr(plain, "temporal"))
        with self.assertRaises(ValueError):
            make_fusion("F1", {"temporal": "patchtst", "embedding_reference": True})
        # the encoder is part of the fusion state, so rebuilt fits restore it
        self.assertTrue(any(k.startswith("temporal.") for k in t1.state_dict()))

    def test_vlt_architectures_resolve_but_stay_out_of_the_registered_plan(self):
        """RCA IT-016: VLT architectures never enlarge the registered WP09 plan, scoring or selection."""
        from wp09 import jobs, train
        for arch in ("A1t1", "A1t1nc"):
            arm, regimes, options = train.arch_spec(arch)
            self.assertEqual((arm, regimes, options["temporal"]), ("F1", 1, "patchtst"))
            self.assertNotIn(arch, train.P["architectures"])
            self.assertFalse(any(c[2] == arch for c in jobs.configs()))
        self.assertEqual(train.arch_spec("A1t1")[2]["cross_channel"], True)
        self.assertEqual(train.arch_spec("A1t1nc")[2]["cross_channel"], False)

    def test_t0x_architecture_resolves_and_starts_at_mantis(self):
        """RCA IT-019: A1x = frozen Mantis + zero-initialized cross-axis layer; not in the registered plan."""
        from wp09 import jobs, train
        arm, regimes, options = train.arch_spec("A1x")
        self.assertEqual((arm, regimes, options["temporal"]), ("F1", 1, "mantis_cross"))
        self.assertFalse(any(c[2] == "A1x" for c in jobs.configs()))
        fusion = make_fusion(arm, options).eval()
        self.assertFalse(fusion.uses_raw_force)
        x = torch.randn(1, 5, 3, 4, 256)
        m = torch.ones(1, 5, 3, 4, dtype=torch.bool)
        m[0, 4] = False  # an event without force
        fx, fm = fusion.force_inputs(dict(x={"F": x}, mask={"F": m}, valid=torch.ones(1, 5, dtype=torch.bool)))
        torch.testing.assert_close(fx, x * m[..., None])  # identity at initialization
        self.assertTrue(torch.equal(fm, m))

    def test_train_cli_accepts_vlt_architectures(self):
        """RCA IT-017 regression: the fit CLI rejected A1t1 (argparse choices from the registered table only)."""
        import inspect

        from wp09 import train
        src = inspect.getsource(train)
        line = next(x for x in src.splitlines() if 'add_argument("arch"' in x)
        self.assertIn("vlt_architectures", line)


if __name__ == "__main__":
    unittest.main()
