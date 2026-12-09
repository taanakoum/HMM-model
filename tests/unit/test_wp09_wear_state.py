"""IT-004 combined wear-rate arm (A1rwW): wear-state descriptors, text independence, photo age decay.

Checks: descriptors are causal; the online rate recovers a steady readout slope and shrinks toward the fleet prior
when evidence is short; damage starts as elapsed time; the condition map starts at zero (the registered HMM at
init); F1 fires on force + text without the replay root flag under independent_text; carried photos lose gate weight
with age under carry_decay, and a one-pass-old photo keeps nearly full weight.
"""

import math
import unittest

import torch
from torch import nn

from tests.unit.test_missing_modality_fusion import B, MODS, N, batch, model
from wp09.reference import make_fusion
from wp09.wear_state import DESCRIPTORS, WearState


def linear_head(d):
    head = nn.Linear(d, 1)
    with torch.no_grad():
        head.weight.zero_()
        head.weight[0, 0] = 1.0
        head.bias.zero_()
    return head


def sequence(rate_um_per_ks, n=40, step_s=100.0, w0=30.0):
    times = torch.arange(1, n + 1, dtype=torch.float64)[None] * step_s
    h = torch.zeros(1, n, 4)
    h[0, :, 0] = (w0 + rate_um_per_ks * times[0] / 1000.0).float() / 100.0  # readout = 100 * h[..., 0] um
    ones = torch.ones(1, n, dtype=torch.bool)
    return h, times, ones


class WearStateDescriptors(unittest.TestCase):
    def test_descriptors_are_causal(self):
        ws = WearState(linear_head(4), 4, 15.0)
        h, t, ones = sequence(25.0)
        d = ws(h, t, ones, ones)
        self.assertEqual(d.shape, (1, 40, DESCRIPTORS))
        for cut in (5, 17, 33):
            g = h.clone()
            g[:, cut:] += torch.randn_like(g[:, cut:])
            torch.testing.assert_close(ws(g, t, ones, ones)[:, :cut], d[:, :cut], rtol=0, atol=0)

    def test_rate_recovers_slope_and_shrinks_to_prior_early(self):
        ws = WearState(linear_head(4), 4, 15.0)
        h, t, ones = sequence(40.0)
        rate = ws(h, t, ones, ones)[0, :, 1] * 20.0
        self.assertLess(abs(float(rate[-1]) - 40.0), 2.0)  # long history: the readout slope
        self.assertLess(abs(float(rate[0]) - 15.0), 0.5)  # one reading: the fleet prior
        self.assertTrue(float(rate[2]) < float(rate[10]) < float(rate[-1]))  # evidence accumulates

    def test_faster_wear_gives_shorter_time_to_threshold(self):
        ws = WearState(linear_head(4), 4, 15.0)
        slow, fast = (ws(*sequence(r)[:2], *sequence(r)[2:] * 2)[0, 20, 3] for r in (10.0, 40.0))
        self.assertGreater(float(slow), float(fast))

    def test_damage_starts_as_elapsed_time_and_condition_map_at_zero(self):
        ws = WearState(linear_head(4), 4, 15.0)
        h, t, ones = sequence(25.0)
        d = ws(h, t, ones, ones)
        torch.testing.assert_close(d[0, :, 4] * 4.0, (t[0] - t[0, 0]) / 1000.0)
        self.assertEqual(float(ws.to_cond(d).abs().max()), 0.0)
        self.assertFalse(any(p.requires_grad for p in ws.wear_head.parameters()))
        self.assertTrue(math.isclose(math.exp(float(ws.log_tau)), 3000.0, rel_tol=1e-9))


class TextAndPhotoAge(unittest.TestCase):
    def test_independent_text_fires_f1_on_force_and_text_without_root_flag(self):
        present = {k: torch.zeros(B, N, dtype=torch.bool) for k in MODS}
        present["F"][:] = True
        present["T"][:] = True
        b = {**batch(present), "interaction": torch.zeros(B, N, dtype=torch.bool)}  # report derived from force
        off = model("F1")
        on = model("F1")
        on.independent_text = True
        with torch.no_grad():
            self.assertFalse(off(b)["cross"].any())
            self.assertTrue(on(b)["cross"].all())
        self.assertTrue(make_fusion("F1", {"independent_text": True}).independent_text)
        self.assertFalse(make_fusion("F1", {}).independent_text)

    def test_carried_photo_loses_weight_with_age(self):
        f = make_fusion("F1", {"carry_decay": True}, True)
        self.assertTrue(f.carry_decay and hasattr(f, "decay_log_tau"))
        self.assertFalse(hasattr(make_fusion("F1", {}, True), "decay_log_tau"))  # registered keys unchanged
        ref = model("F1")
        f.load_state_dict({**ref.state_dict(), "decay_log_tau": f.decay_log_tau.detach()}, strict=True)
        plain = model("F1")
        plain.carry = True
        present = {k: torch.zeros(B, N, dtype=torch.bool) for k in MODS}
        present["I"][:, 0] = True
        present["F"][:, 1:] = True
        b = batch(present)
        b["times"] = torch.tensor([[0.0, 97.0, 3000.0, 9000.0]] * B, dtype=b["times"].dtype)
        b["capture"] = b["times"][..., None].expand(B, N, 3).clone()
        with torch.no_grad():
            wd, wp = f(b)["weights"][..., 1], plain(b)["weights"][..., 1]
        self.assertTrue((wd[:, 1:] <= wp[:, 1:] + 1e-7).all())  # decay only lowers carried weight
        self.assertTrue((wd[:, 1] > 0.9 * wp[:, 1]).all())  # one pass old: nearly full weight
        self.assertTrue((wd[:, 3] < wd[:, 2]).all())  # older photo, less weight


if __name__ == "__main__":
    unittest.main()
