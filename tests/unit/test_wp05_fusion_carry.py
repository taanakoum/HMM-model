"""IT-002: fusion_carry_forward switch (wp05.fusion.Fusion.carry).

Default off = registered fusion. On: per modality the fresh content or else the latest content delivered so far
enters the gate and F1; F1 fires on >= 2 distinct present modalities. Checks: default, a past photo is weighed with
later force and F1 fires, the switch is causal, never-delivered (outage) content has no influence and no gradient,
force+text in one event fire F1 without the independent-root flag, and the switch reaches rebuilt fits.
"""

import unittest

import torch

from tests.unit.test_missing_modality_fusion import B, MODS, N, batch, model, poison
from wp09.reference import RefFusion, make_fusion


def carried(arm):
    f = model(arm)
    f.carry = True
    return f


def none():
    return {k: torch.zeros(B, N, dtype=torch.bool) for k in MODS}


class FusionCarry(unittest.TestCase):
    def test_default_is_registered_fusion(self):
        self.assertFalse(model("F1").carry)
        self.assertFalse(make_fusion("F1", {}).carry)
        self.assertFalse(make_fusion("F1", {"embedding_reference": True}).carry)
        self.assertTrue(make_fusion("F1", {}, True).carry)
        f = make_fusion("F1", {"embedding_reference": True}, True)
        self.assertTrue(f.carry and isinstance(f, RefFusion))

    def test_past_photo_is_weighed_with_later_force_and_f1_fires(self):
        present = none()
        present["I"][:, 0] = True  # photo on its own inspection event
        present["F"][:, 1:] = True  # later force readings
        b = batch(present)
        c = {**b, "x": {k: v.clone() for k, v in b["x"].items()}}
        c["x"]["I"][:, 0] += 5.0
        off, on = model("F1"), carried("F1")
        with torch.no_grad():
            a0, a1, p1 = off(b), on(b), on(c)
        self.assertFalse(a0["cross"].any())
        self.assertTrue((a0["weights"][:, 1:, 1] == 0).all())
        self.assertTrue(a1["cross"][:, 1:].all())
        self.assertFalse(a1["cross"][:, 0].any())  # one modality only
        self.assertTrue((a1["weights"][:, 1:, 1] > 0).all())
        self.assertFalse(a1["fresh"][:, 1:, 1].any())  # carried, not fresh
        self.assertFalse(torch.equal(a1["h"][:, 1:], p1["h"][:, 1:]))  # the photo now shapes later evidence

    def test_carry_is_causal(self):
        present = {k: torch.ones(B, N, dtype=torch.bool) for k in MODS}
        present["I"][:, 1:] = False
        b = batch(present)
        f = carried("F1")
        for t in range(1, N):
            c = {**b, "x": {k: v.clone() for k, v in b["x"].items()}}
            for k in MODS:
                c["x"][k][:, t:] += 3.0
            with torch.no_grad():
                torch.testing.assert_close(f(b)["h"][:, :t], f(c)["h"][:, :t], rtol=0, atol=0)

    def test_never_delivered_modality_has_no_influence_or_gradient(self):
        for arm in ("F0", "F1"):
            f = carried(arm)
            present = none()
            present["F"][:, ::2] = True
            present["T"][:, 1] = True  # image never delivered (outage view)
            b = batch(present)
            with torch.no_grad():
                a, p = f(b), f(poison(b))
            self.assertTrue((a["weights"][..., 1] == 0).all())
            for key in ("h", "weights", "direct"):
                torch.testing.assert_close(a[key], p[key], rtol=0, atol=0)
            x = {k: v.clone().requires_grad_(True) for k, v in b["x"].items()}
            out = f({**b, "x": x})
            (out["h"].sum() + out["direct"].sum()).backward()
            self.assertTrue(x["I"].grad is None or (x["I"].grad == 0).all())

    def test_force_and_text_in_one_event_fire_without_root_flag(self):
        present = none()
        present["F"][:] = True
        present["T"][:] = True
        b = {**batch(present), "interaction": torch.zeros(B, N, dtype=torch.bool)}
        with torch.no_grad():
            self.assertFalse(model("F1")(b)["cross"].any())
            self.assertTrue(carried("F1")(b)["cross"].all())


if __name__ == "__main__":
    unittest.main()
