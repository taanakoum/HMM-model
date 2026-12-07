"""IT-002: the wear-auxiliary arm (A1rw) trains a wear head on FIT tools' readings only, never leaks them.

Synthetic cohort (tests/unit/synthetic_wp09.py); wear readings are injected through wp09.paths.wear_readings.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic_wp09 as sy  # noqa: E402

from wp09 import train  # noqa: E402

CEIL = {"fusion": 12, "hmm": 1, "expert": 1, "joint": 1}


def readings_for(series, tails, scramble=()):
    """Wear rises with the fraction of life used (as flank wear does); `scramble` tools get random values."""
    rng = np.random.default_rng(7)
    out = {}
    for u, s in series.items():
        life = tails[u]["endpoint_s"]
        out[u] = {str(e): (float(rng.uniform(0, 400)) if u in scramble else 30.0 + 100.0 * t / life)
                  for e, t in zip(s.ids, s.tau)}
    return out


class WearAuxiliary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.fold, cls.s, tails, labels, cls.events = sy.cohort(matwi_like=False, n_pass=16)
        cls.tails = {u: tails[u] for u in cls.fold["train"]}
        cls.all_tails = tails
        cls.known = {e: y for e, y in labels.items() if e.split("/")[0] in cls.fold["train"]}
        cls.split = train.roles_split("nonastreda", 0, cls.fold, "inner0")

    def fit(self, arch, readings, ceilings=CEIL):
        with mock.patch.object(train.paths, "wear_readings", lambda ds: readings):
            r, _ = train.fit_and_forecast("nonastreda", 0, arch, 0, "inner0", self.fold, self.s, self.tails,
                                          self.known, self.events, ceilings=ceilings)
        return r

    def test_head_uses_fit_tools_readings_only(self):
        r = self.fit("A1rw", readings_for(self.s, self.all_tails))
        fit = self.split["fit"]
        expected = sum(len(self.s[u].ids) for u in fit)
        self.assertEqual(r["wear_auxiliary"]["readings"], expected)
        self.assertEqual(r["wear_auxiliary"]["fit_tools"], len(fit))
        self.assertEqual(r["wear_auxiliary"]["weight"], 0.2)
        self.assertIn("skipped", r["wear_sensor"])  # IT-007: on CPU the in-fit sensor is skipped, the fit completes

    def test_monitor_and_prediction_tools_readings_are_never_read(self):
        """Direct access audit (CPU fits are not bit-reproducible across calls, so weights cannot be compared):
        every tool and event whose reading is touched is recorded; only fit tools may appear."""
        touched_tools, touched_events = set(), set()

        class Events(dict):
            def __init__(self, tool, d):
                super().__init__(d)
                self.tool = tool

            def items(self):
                touched_events.update((self.tool, e) for e in self.keys())
                return super().items()

            def __getitem__(self, e):
                touched_events.add((self.tool, e))
                return super().__getitem__(e)

            def get(self, e, default=None):
                touched_events.add((self.tool, e))
                return super().get(e, default)

        class Tools(dict):
            def get(self, u, default=None):
                touched_tools.add(u)
                return super().get(u, default)

            def __getitem__(self, u):
                touched_tools.add(u)
                return super().__getitem__(u)

            def items(self):
                touched_tools.update(self.keys())
                return super().items()

        rd = Tools({u: Events(u, d) for u, d in readings_for(self.s, self.all_tails).items()})
        r = self.fit("A1rw", rd)
        fit = set(self.split["fit"])
        self.assertTrue(touched_tools, "the wear readings were never read")
        self.assertLessEqual(touched_tools, fit)
        self.assertLessEqual({u for u, _ in touched_events}, fit)
        self.assertIsNotNone(r["wear_auxiliary"])

    def test_fit_tools_readings_do_shape_the_fit(self):
        a = self.fit("A1rw", readings_for(self.s, self.all_tails))
        b = self.fit("A1rw", readings_for(self.s, self.all_tails, scramble=set(self.split["fit"])))
        self.assertNotEqual(a["wear_auxiliary"]["fit_wear_mae_um"], b["wear_auxiliary"]["fit_wear_mae_um"])

    def test_wear_head_learns_better_than_the_mean(self):
        rd = readings_for(self.s, self.all_tails)
        r = self.fit("A1rw", rd, ceilings={"fusion": 40, "hmm": 1, "expert": 1, "joint": 1})
        vals = np.array([w for u in self.split["fit"] for w in rd[u].values()])
        self.assertLess(r["wear_auxiliary"]["fit_wear_mae_um"], float(np.mean(np.abs(vals - vals.mean()))))

    def test_control_arm_has_no_wear_target(self):
        r = self.fit("A1r", readings_for(self.s, self.all_tails))
        self.assertIsNone(r["wear_auxiliary"])


if __name__ == "__main__":
    unittest.main()
