import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from wp04 import cache
from wp04.adapters import CoordinateScale, TokenAdapters
from wp04.encoders import (
    force_chunks,
    force_tokens,
    image_transform,
    spatial_pool,
    last_valid,
    text_tokens,
)
from wp04.run import identity


class EncoderContracts(unittest.TestCase):
    def test_prefix_clock_gaps_and_hidden_channels(self):
        x = np.tile(np.arange(9000.0)[:, None], (1, 3))
        t = np.arange(len(x)) / 1000
        p = force_chunks(x, t, 1000, 8192)
        self.assertEqual(tuple(p.values.shape), (48, 1, 512))
        for i in range(16):
            idx = np.flatnonzero(p.axes == 1)[i]
            self.assertEqual((int(p.values[idx, 0, 0]), p.bins[idx]), (512 * i, i // 4))
            np.testing.assert_allclose(
                p.intervals[idx], [0.512 * i, 0.512 * (i + 1)], atol=1e-14
            )
        x[8192:] = np.nan
        x[:, 1] = np.inf
        masked = force_chunks(x, t, 1000, 8192, (True, False, True))
        torch.testing.assert_close(masked.values, p.values[p.axes != 1])
        x[550, 2] = np.nan
        valid = np.arange(len(t)) != 5200
        g = force_chunks(x[valid], t[valid], 1000, 8191)
        self.assertEqual(
            np.bincount(g.bins[g.axes == 0], minlength=4).tolist(), [4, 4, 3, 4]
        )
        self.assertEqual(
            np.bincount(g.bins[g.axes == 2], minlength=4).tolist(), [3, 4, 3, 4]
        )
        short = force_chunks(x, t, 1000, 600)
        self.assertTrue((short.bins == 3).all())
        np.testing.assert_allclose(short.intervals[0], [0.088, 0.6])
        absent = force_chunks(x, t, 1000, 100)
        self.assertFalse(force_tokens(None, absent)[1].any())

    def test_spatial_order_geometry_and_last_valid(self):
        h = torch.arange(257.0)[None, :, None].expand(1, 257, 384)
        ref = [0] + [
            np.mean([1 + 16 * y + x for y in range(i, i + 8) for x in range(j, j + 4)])
            for i in (0, 8)
            for j in (0, 4, 8, 12)
        ]
        np.testing.assert_allclose(spatial_pool(h)[0, :, 0], ref)
        with self.assertRaises(ValueError):
            spatial_pool(torch.zeros(1, 261, 384))
        im = Image.new("RGB", (1000, 800), (255, 0, 0))
        px, b = image_transform(im, (250, 200, 850, 500))
        self.assertTrue(b[0] <= 250 and b[1] <= 200 and b[2] >= 850 and b[3] >= 500)
        self.assertEqual(tuple(px.shape), (3, 224, 224))
        self.assertAlmostEqual(px[0, 0, 0].item(), (1 - 0.485) / 0.229, places=6)
        v = torch.tensor(
            [
                [[1.0, 2.0], [3.0, 4.0], [15.0, 0.0]],
                [[0.0, 9.0], [5.0, 12.0], [8.0, 15.0]],
            ]
        )
        mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
        np.testing.assert_allclose(
            last_valid(v, mask)[:, 0], [[0.6, 0.8], [8 / 17, 15 / 17]], atol=1e-7
        )
        self.assertEqual(text_tokens(None, None, [" "])[0].count_nonzero(), 0)

    def test_tool_balanced_fold_scales_and_masks(self):
        s = CoordinateScale(2)
        s.fit(
            {
                "a": (
                    torch.tensor([[0.0, float("nan")]]),
                    torch.tensor([[True, False]]),
                ),
                "b": (
                    torch.tensor([[4.0, 1.0]] * 4),
                    torch.ones(4, 2, dtype=torch.bool),
                ),
            },
            ["a", "b"],
        )
        torch.testing.assert_close(s.mean, torch.tensor([2.0, 1.0]))
        self.assertAlmostEqual(float(s.sd[0]), 2.0)
        with self.assertRaises(ValueError):
            s.fit({}, ["test"])
        torch.manual_seed(9)
        model = TokenAdapters().eval()
        for scaler in model.scales.values():
            w = len(scaler.mean)
            scaler.fit(
                {
                    "source": (
                        torch.stack((torch.zeros(w), torch.ones(w))),
                        torch.ones(2, 1, dtype=torch.bool),
                    )
                },
                ["source"],
            )
        fm = torch.ones(2, 1, 3, 4, dtype=torch.bool)
        fm[1] = False
        fm[0, 0, 1] = False
        im = torch.tensor([True, False])[:, None, None].expand(2, 1, 9)
        tm = im[:, :, :1]
        k = torch.zeros(2, 1, 60, dtype=torch.bool)
        k[0, 0, :16] = True

        def payload(m, w):
            return (
                torch.randn(*m.shape, w)
                .masked_fill(~m[..., None], torch.nan)
                .requires_grad_()
            )

        f, i, t = payload(fm, 256), payload(im, 384), payload(tm, 1024)
        physical = torch.where(k, 1.0, torch.nan)
        ref = torch.full((2, 1, 3, 3), torch.nan)
        ref[0, 0, 0] = torch.tensor([1, 0, 0.0])
        axes = fm.any(-1)
        result = model(f, fm, i, im, t, tm, physical, k, ref, axes)
        poisoned = k.clone()
        poisoned[0, 0, 16:32] = True
        poisoned[0, 0, 48] = True
        alt = model(f, fm, i, im, t, tm, physical, poisoned, ref, axes)
        torch.testing.assert_close(alt["force"][0], result["force"][0], rtol=0, atol=0)
        for name, n in (("force", 16), ("image", 9), ("text", 1)):
            z, mask = result[name]
            self.assertEqual(tuple(z.shape), (2, 1, n, 64))
            self.assertTrue(torch.isfinite(z).all())
            self.assertEqual(z[~mask].count_nonzero(), 0)
        self.assertEqual(result["force"][1].sum(), 9)
        sum(z.square().sum() for z, _ in result.values()).backward()
        self.assertTrue(torch.isfinite(f.grad).all())
        self.assertEqual(f.grad[~fm].count_nonzero(), 0)

    def test_atomic_cache_and_incompatible_metadata(self):
        event = dict(
            dataset="toy",
            tool="unit",
            event_id="test",
            clock_version="test",
            source_hash="abc",
            tau_s=1.0,
            capture_ns=None,
            availability_ns=None,
            availability_basis="ordinal",
        )
        meta = identity("image", event, [True], ["image-1"], {}, {}, {})
        v = np.ones((9, 384), np.float32)
        m = np.ones(9, bool)
        with tempfile.TemporaryDirectory() as tmp:
            path = cache.store(tmp, meta, v, m)
            with self.assertRaises(ValueError):
                cache.store(tmp, meta, 2 * v, m)
            with self.assertRaises(FileNotFoundError):
                cache.load(tmp, {**meta, "split": "different"})
            with self.assertRaises(ValueError):
                cache.store(tmp, meta, v.astype(float), m)
            with patch("wp04.cache.np.savez", side_effect=OSError("interrupted")):
                with self.assertRaises(OSError):
                    cache.store(tmp, {**meta, "tool": "other"}, v, m)
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            with np.load(path) as f:
                header = str(f["header"])
            np.savez(path, header=header, values=2 * v, mask=m)
            with self.assertRaises(ValueError):
                cache.load(tmp, meta)
