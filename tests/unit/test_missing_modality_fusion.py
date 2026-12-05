"""Adversarial missing-modality checks through TokenAdapters -> Fusion (F0 and F1).

Absent content is filled with huge values; it must not change fresh evidence, gate weights,
F1 interaction, or receive gradient. Covers all 7 nonempty subsets, all-missing, stale history,
partial force axes, and the F1 single-modality interaction rule.
"""

import itertools
import unittest

import torch

from wp05.batch import SHAPES
from wp05.fusion import Fusion

B, N = 2, 4
MODS = "FIT"


def batch(present, seed=0):
    """present: dict modality -> bool tensor [B,N] (event carries fresh content)."""
    g = torch.Generator().manual_seed(seed)
    x = {k: torch.randn(B, N, *s, generator=g) for k, s in SHAPES.items()}
    mask = {k: present[k].reshape(B, N, *([1] * (len(s) - 1))).expand(B, N, *s[:-1]).clone()
            for k, s in SHAPES.items()}
    physical = torch.randn(B, N, 60, generator=g)
    physical[~present["F"]] = torch.nan
    quality = torch.rand(B, N, 3, 5, generator=g)
    for m, k in enumerate(MODS):
        quality[..., m, :][~present[k]] = torch.nan
    times = torch.arange(1, N + 1, dtype=torch.float64).expand(B, N) * 100
    return dict(valid=torch.ones(B, N, dtype=torch.bool), query=torch.ones(B, N, dtype=torch.bool),
                interaction=torch.ones(B, N, dtype=torch.bool), times=times.clone(),
                capture=times[..., None].expand(B, N, 3).clone(), quality=quality, physical=physical,
                reference=torch.zeros(B, N, 3, 3), axes=present["F"][..., None].expand(B, N, 3).clone(),
                object_count=torch.ones(B, N, dtype=torch.long), x=x, mask=mask)


def model(arm):
    torch.manual_seed(0)
    f = Fusion(arm).eval()
    full = batch({k: torch.ones(B, N, dtype=torch.bool) for k in MODS}, seed=9)
    f.fit_scales({"u0": dict(x={k: v[:1] for k, v in full["x"].items()},
                             mask={k: v[:1] for k, v in full["mask"].items()},
                             physical=full["physical"][:1], quality=full["quality"][:1])}, ["u0"])
    return f


def poison(b):
    """Overwrite every absent content slot with huge values (masks unchanged)."""
    c = {**b, "x": {k: v.clone() for k, v in b["x"].items()}}
    for k in MODS:
        c["x"][k][~b["mask"][k]] = 1e6
    c["physical"] = torch.where(b["physical"].isfinite(), b["physical"], torch.tensor(1e6))
    return c


EVIDENCE = ("h", "weights", "fresh", "active", "reliability")


class MissingModality(unittest.TestCase):
    def test_all_subsets_absent_content_has_no_influence(self):
        for arm in ("F0", "F1"):
            f = model(arm)
            for r in range(0, 4):
                for subset in itertools.combinations(MODS, r):
                    present = {k: torch.full((B, N), k in subset) for k in MODS}
                    b = batch(present, seed=r)
                    with torch.no_grad():
                        a, p = f(b), f(poison(b))
                    for key in EVIDENCE + ("direct", "status_context", "chi_post"):
                        self.assertTrue(torch.equal(a[key], p[key]), f"{arm} {subset} {key}")
                        if a[key].is_floating_point():
                            self.assertTrue(torch.isfinite(a[key]).all(), f"{arm} {subset} {key}")
                    w = a["weights"]
                    if subset:
                        torch.testing.assert_close(w.sum(-1), torch.ones(B, N))
                        for m, k in enumerate(MODS):
                            if k not in subset:
                                self.assertTrue((w[..., m] == 0).all())
                    else:  # all-missing: no evidence, no softmax over an empty set
                        self.assertFalse(a["active"].any())
                        self.assertTrue((w == 0).all() and (a["h"] == 0).all())

    def test_no_gradient_into_absent_content(self):
        for arm in ("F0", "F1"):
            f = model(arm).train()
            present = {"F": torch.tensor([[1, 0, 1, 0], [0, 0, 1, 1]], dtype=torch.bool),
                       "I": torch.tensor([[0, 1, 1, 0], [1, 0, 0, 1]], dtype=torch.bool),
                       "T": torch.tensor([[1, 0, 0, 0], [0, 1, 0, 1]], dtype=torch.bool)}
            b = batch(present)
            for k in MODS:
                b["x"][k].requires_grad_()
            torch.manual_seed(1)
            out = f(b)
            (out["h"].square().sum() + out["direct"].square().sum()).backward()
            for k in MODS:
                g = b["x"][k].grad
                self.assertTrue(torch.isfinite(g).all())
                self.assertEqual(g[~b["mask"][k]].abs().max().item(), 0.0, f"{arm} {k}")
                self.assertGreater(g[b["mask"][k]].abs().max().item(), 0.0, f"{arm} {k}")

    def test_stale_history_is_not_fresh_evidence(self):
        f = model("F1")
        present = {k: torch.zeros(B, N, dtype=torch.bool) for k in MODS}
        present["I"][:, 0] = True  # one image at event 0, then only force
        present["F"][:, 1:] = True
        b = batch(present)
        c = {**b, "x": {k: v.clone() for k, v in b["x"].items()}}
        c["x"]["I"][:, 0] += 5.0  # different past image content
        with torch.no_grad():
            a, p = f(b), f(c)
        self.assertFalse(a["fresh"][:, 1:, 1].any())
        self.assertTrue((a["weights"][:, 1:, 1] == 0).all())
        torch.testing.assert_close(a["h"][:, 1:], p["h"][:, 1:], rtol=0, atol=0)  # evidence unchanged
        self.assertFalse(torch.equal(a["chi_post"][:, 1:], p["chi_post"][:, 1:]))  # history may differ
        self.assertTrue(a["seen"][:, 1:, 1].all())

    def test_f1_interaction_off_below_two_fresh_modalities(self):
        f = model("F1")
        for k in MODS:
            present = {m: torch.full((B, N), m == k) for m in MODS}
            b = batch(present)
            off = {**b, "interaction": torch.zeros(B, N, dtype=torch.bool)}
            with torch.no_grad():
                torch.testing.assert_close(f(b)["h"], f(off)["h"], rtol=0, atol=0)

    def test_partially_masked_tokens_excluded_from_pooling(self):
        """Poison adapter OUTPUT tokens at masked positions inside active events."""
        for arm in ("F0", "F1"):
            f = model(arm)
            present = {k: torch.ones(B, N, dtype=torch.bool) for k in MODS}
            b = batch(present)
            b["axes"][:, :, 2] = False  # hidden Fz axis -> masked axis/bin tokens
            b["mask"]["I"][:, :, 5:] = False  # partial image grid
            clean = f.adapters.forward

            def poisoned(*args, **kw):
                out = clean(*args, **kw)
                return {k: (torch.where(m[..., None], t, torch.full_like(t, 1e4)), m) for k, (t, m) in out.items()}

            with torch.no_grad():
                a = f(b)
                f.adapters.forward = poisoned
                p = f(b)
                f.adapters.forward = clean
            for key in EVIDENCE + ("direct",):
                torch.testing.assert_close(a[key], p[key], rtol=0, atol=0, msg=f"{arm} {key}")

    def test_padding_events_supply_no_evidence(self):
        for arm in ("F0", "F1"):
            f = model(arm)
            b = batch({k: torch.ones(B, N, dtype=torch.bool) for k in MODS})
            b["valid"][:, -1] = False  # padded slot that still holds data
            with torch.no_grad():
                out = f(b)
            self.assertFalse(out["fresh"][:, -1].any())
            self.assertTrue((out["weights"][:, -1] == 0).all() and (out["h"][:, -1] == 0).all())

    def test_hidden_force_axis_has_no_influence(self):
        f = model("F0")
        present = {k: torch.ones(B, N, dtype=torch.bool) for k in MODS}
        b = batch(present)
        b["axes"][..., 2] = False  # Fz unavailable at source
        c = {**b, "x": {k: v.clone() for k, v in b["x"].items()}, "physical": b["physical"].clone()}
        c["x"]["F"][:, :, 2] = 1e6
        c["physical"][..., 32:48] = 1e6  # Fz descriptor block
        with torch.no_grad():
            torch.testing.assert_close(f(b)["h"], f(c)["h"], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
