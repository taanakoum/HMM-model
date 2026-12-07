"""RCA IT-022 (VLT-HMM M3, spec §19, §39.3 fusion items): F2 reliability-gated modality attention and time-centric
cross-attention."""
import unittest

import torch

from wp05.fusion import F2_CHUNK, Fusion, masked_softmax


def fake_inputs(n=5, force=True, image=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    B, N = 1, n
    z = torch.randn(B, N, 3, 64, generator=g)
    lengths = (16, 10, 6)
    content = []
    for m, L in enumerate(lengths):
        items = torch.randn(B, N, L, 64, generator=g)
        mask = torch.ones(B, N, L, dtype=torch.bool)
        content.append((items, mask))
    fresh = torch.zeros(B, N, 3, dtype=torch.bool)
    fresh[..., 0] = force
    fresh[0, ::2, 1] = image  # photos on alternate events
    seen = torch.ones(B, N, 3, dtype=torch.bool)
    post = torch.randn(B, N, 3, 64, generator=g)
    post_age = torch.rand(B, N, 3, generator=g)
    qa = torch.randn(B, N, 3, 5, generator=g)
    known = torch.ones(B, N, 3, 5, dtype=torch.bool)
    age = torch.rand(B, N, 3, generator=g)
    gate = torch.randn(B, N, 3, generator=g)
    active = fresh.any(-1)
    return [z, content, fresh, seen, post, post_age, qa, known, age, gate, active]


class F2Fusion(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.f2 = Fusion("F2").eval()
        self.f2r = Fusion("F2r").eval()

    def test_masked_softmax_properties(self):
        logits = torch.tensor([[1e4, -3.0, 2.0], [0.0, 0.0, 0.0], [5.0, 1.0, -1e4]])
        mask = torch.tensor([[True, False, True], [False, False, False], [False, True, True]])
        w = masked_softmax(logits, mask)
        self.assertTrue(torch.isfinite(w).all())
        self.assertTrue((w >= 0).all())
        self.assertTrue(torch.equal(w[~mask], torch.zeros_like(w[~mask])))
        torch.testing.assert_close(w[[0, 2]].sum(-1), torch.ones(2))
        self.assertEqual(w[1].sum().item(), 0.0)

    def test_alpha_nonnegative_sums_to_one_and_zero_on_absent(self):
        for f in (self.f2, self.f2r):
            args = fake_inputs()
            h, alpha, diag = f.f2(*args)
            fresh, active = args[2], args[10]
            self.assertTrue((alpha >= 0).all())
            torch.testing.assert_close(alpha[active].sum(-1), torch.ones(int(active.sum())))
            self.assertTrue((alpha[~fresh] == 0).all())
            self.assertTrue(torch.isfinite(h).all())

    def test_fallback_query_when_force_absent_and_zero_output_without_fresh_evidence(self):
        args = fake_inputs(force=False)
        h, alpha, diag = self.f2.f2(*args)
        active = args[10]
        self.assertTrue(diag["f2_fallback_used"][active].all())
        self.assertTrue((h[~active] == 0).all())
        args = fake_inputs(force=True)
        _, _, diag = self.f2.f2(*args)
        self.assertFalse(diag["f2_fallback_used"].any())

    def test_masked_content_cannot_influence_the_output(self):
        args = fake_inputs()
        h, *_ = self.f2.f2(*args)
        items, mask = args[1][1]  # image content
        mask = mask.clone()
        mask[0, 1, 3:] = False  # event 1: part of the image entries invalid
        args[1][1] = (items, mask)
        h1, *_ = self.f2.f2(*args)
        items2 = items.clone()
        items2[0, 1, 3:] = 1e4  # change only the invalid entries
        items2[0, 3] = -1e4  # image not fresh at odd events: its content must not matter
        args[1][1] = (items2, mask)
        h2, *_ = self.f2.f2(*args)
        torch.testing.assert_close(h1, h2)

    def test_earlier_summaries_only_condition_never_create_evidence(self):
        args = fake_inputs(force=False, image=False)  # nothing fresh anywhere
        h, alpha, _ = self.f2.f2(*args)
        self.assertTrue((h == 0).all() and (alpha == 0).all())

    def test_event_outputs_do_not_depend_on_batch_size(self):
        """Prefix invariance for the causality probe: chunked Path B, bitwise."""
        n = 2 * F2_CHUNK + 3
        args = fake_inputs(n=n)
        full, *_ = self.f2.f2(*args)
        for k in (1, 7, F2_CHUNK + 1):
            pre = fake_inputs(n=n)
            pre[10] = pre[10].clone()
            pre[10][0, k:] = False
            pre[2] = pre[2].clone()
            pre[2][0, k:] = False
            h, *_ = self.f2.f2(*pre)
            self.assertTrue(torch.equal(h[0, :k], full[0, :k]))

    def test_full_forward_contract_unchanged(self):
        self.assertEqual(Fusion("F0").arm, "F0")
        with self.assertRaises(ValueError):
            Fusion("F9")
        self.assertTrue(hasattr(self.f2, "f2_attn") and not hasattr(Fusion("F1"), "f2_attn"))

    def test_f2_architectures_resolve_and_stay_out_of_the_registered_plan(self):
        from wp09 import jobs, train
        for arch, arm in (("F2w16", "F2"), ("F2rw16", "F2r")):
            a, regimes, options = train.arch_spec(arch)
            self.assertEqual((a, regimes, options["evidence_temper"]), (arm, 1, 0.0625))
            self.assertNotIn(arch, train.P["architectures"])
            self.assertFalse(any(c[2] == arch for c in jobs.configs()))


if __name__ == "__main__":
    unittest.main()
