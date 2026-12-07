"""IT-005: the CT-HMM degradation stages can only move forward and failure is absorbing, for ANY parameters and
conditions (not only at initialisation). The filtered posterior's expected stage may still dip when evidence says
the tool is less worn than believed: that is Bayesian belief revision, not a backward transition of the state."""

import unittest

import torch

from wp03.model import CoreConfig, FactorialHMM


class ForwardOnly(unittest.TestCase):
    def models(self):
        for regimes in (1, 3):
            torch.manual_seed(regimes)
            m = FactorialHMM(CoreConfig(regimes=regimes), training_mean_life_s=3000.0)
            with torch.no_grad():  # move far from the initialisation: random rates and embeddings
                for p in m.parameters():
                    p.add_(torch.randn_like(p) * 2.0)
            yield m

    def stage_of(self, m):
        s = m.config.states
        return torch.cat((m.stage, torch.tensor([m.config.stages])))  # failure = one past the last stage

    def test_rates_never_point_to_an_earlier_stage(self):
        for m in self.models():
            st = self.stage_of(m)
            for _ in range(5):
                q = m.generator(torch.randn(m.config.conditions, dtype=torch.float64) * 3).detach()
                s = m.config.states
                off = q.clone()
                off.fill_diagonal_(0)
                src, dst = torch.where(off > 0)
                self.assertTrue(bool((st[dst] >= st[src]).all()), "a positive rate points to an earlier stage")
                # within a stage only regime switches; across stages only +1 (or failure from the last stage)
                jump = st[dst] - st[src]
                self.assertTrue(bool(((jump == 0) | (jump == 1)).all()))
                self.assertTrue(bool((q[s] == 0).all()), "failure must be absorbing (zero row)")
                self.assertTrue(torch.allclose(q.sum(-1), torch.zeros(s + 1, dtype=q.dtype), atol=1e-9))

    def test_transition_probabilities_put_no_mass_on_earlier_stages(self):
        for m in self.models():
            st = self.stage_of(m)
            back = st[None, :] < st[:, None]  # [i, j]: j is an earlier stage than i
            q = m.generator(torch.zeros(m.config.conditions, dtype=torch.float64)).detach()
            for dt in (0.01, 1.0, 10.0, 100.0):
                P = torch.linalg.matrix_exp(q * dt)
                self.assertLessEqual(float(P[back].abs().max()) if back.any() else 0.0, 1e-12)
                self.assertTrue(torch.allclose(P.sum(-1), torch.ones(len(P), dtype=P.dtype), atol=1e-9))
                self.assertGreaterEqual(float(P.min()), -1e-12)


if __name__ == "__main__":
    unittest.main()
