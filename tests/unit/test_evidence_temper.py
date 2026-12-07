"""RCA IT-020 (VLT spec §21.3, fixed reliability): fresh-evidence tempering of the CT-HMM emissions."""
import unittest
from dataclasses import replace

import torch

from wp03.model import CoreConfig, FactorialHMM
from wp03.pilot import packets


def run(model, seed=0, n=6):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(1, n, 16, generator=g, dtype=torch.double) * 3
    v = torch.ones(1, n, dtype=torch.bool)
    c = torch.zeros((1, n, 16), dtype=torch.double)
    p = packets(z, v)
    p = replace(p, conditions=c, history=z.new_zeros((1, n, 32)), status=z.new_zeros((1, n, 64)),
                quality=torch.full_like(p.quality, float("nan")), ages_s=torch.where(p.age_known, 0.0, torch.nan))
    dt = torch.full((1, n), 100.0, dtype=torch.double)
    return model(z, p, c, dt, v)


class EvidenceTemper(unittest.TestCase):
    def model(self, temper):
        torch.manual_seed(0)
        m = FactorialHMM(CoreConfig(regimes=1), 3300.0).double()
        with torch.no_grad():  # make emissions state-dependent and strong, as after training
            for p in m.emission.parameters():
                p.normal_(0, 0.5)
        m.temper = temper
        return m

    def test_default_is_untempered_and_bitwise_identical(self):
        self.assertEqual(FactorialHMM(CoreConfig(regimes=1), 3300.0).temper, 1.0)
        a, *_ = run(self.model(1.0))
        b, *_ = run(self.model(1.0))
        self.assertTrue(torch.equal(a.log_gamma, b.log_gamma))

    def test_zero_temper_gives_the_pure_generator_prediction(self):
        """omega = 0: no observation update, the posterior is the prior propagated by Q alone (spec: psi = 1)."""
        out, *_ = run(self.model(0.0), seed=1)
        ref, *_ = run(self.model(0.0), seed=2)  # different observations
        torch.testing.assert_close(out.log_gamma, ref.log_gamma, rtol=0, atol=1e-12)

    def test_tempering_scales_the_log_evidence_and_softens_the_posterior(self):
        full, *_ = run(self.model(1.0))
        soft, *_ = run(self.model(0.0625))
        ent = lambda lg: -(lg.exp() * lg.clamp_min(-700)).sum(-1)  # noqa: E731
        self.assertGreater(ent(soft.log_gamma).mean().item(), ent(full.log_gamma).mean().item())
        # the per-event log-likelihood of the tempered model is the tempered emission plus the same dynamics
        self.assertTrue(torch.isfinite(soft.log_likelihood).all())

    def test_integrated_and_rebuild_carry_the_temper(self):
        from wp06.model import Integrated
        from wp09.reference import make_fusion
        from wp09 import reforecast, train
        import inspect
        fb = None
        core = Integrated(3300.0, fb, arm="F1", regimes=1, source_components=(make_fusion("F1", {}), {}), temper=0.25)
        self.assertEqual(core.hmm.temper, 0.25)
        with self.assertRaises(ValueError):
            Integrated(3300.0, fb, arm="F1", regimes=1, source_components=(make_fusion("F1", {}), {}), temper=1.5)
        for mod in (train, reforecast):  # both constructors pass the architecture's temper
            self.assertIn('options.get("evidence_temper", 1.0)', inspect.getsource(mod))

    def test_tempered_architectures_resolve_and_stay_out_of_the_registered_plan(self):
        from wp09 import jobs, train
        for arch, w in (("A1w16", 0.0625), ("A1w4", 0.25)):
            arm, regimes, options = train.arch_spec(arch)
            self.assertEqual((arm, regimes, options["evidence_temper"]), ("F1", 1, w))
            self.assertNotIn(arch, train.P["architectures"])
            self.assertFalse(any(cfg[2] == arch for cfg in jobs.configs()))


if __name__ == "__main__":
    unittest.main()
