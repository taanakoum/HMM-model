"""IT-005: life-third report arithmetic and scope (inner results only unless --outer)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from wp09 import life_thirds as L


def rec(y, tau, mean, passage):
    return {"physical/natural": dict(y=y, tau_s=tau, mean=mean, passage=passage)}


class LifeThirds(unittest.TestCase):
    def test_thirds_by_fraction_of_life(self):
        # endpoint 900 s for every event: tau 100 (early), 400 (mid), 700 (late)
        t = L.thirds_of(dict(y=[800.0, 500.0, 200.0], tau_s=[100.0, 400.0, 700.0], mean=[700.0, 500.0, 300.0],
                             passage=[800.0, 400.0, 200.0]), life=900.0)
        self.assertEqual(t["neural"]["early"], 100.0)
        self.assertEqual(t["neural"]["mid"], 0.0)
        self.assertEqual(t["neural"]["late"], 100.0)
        self.assertEqual(t["first_passage"]["mid"], 100.0)
        self.assertEqual(t["elapsed"]["overall"], 0.0)  # life = endpoint: elapsed is exact

    def test_missing_labels_are_skipped(self):
        self.assertIsNone(L.thirds_of(dict(y=[None, 0.0], tau_s=[1.0, 2.0], mean=[1.0, 1.0], passage=[1.0, 1.0]), 10.0))

    def test_inner_only_by_default(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for role, mae in (("inner0", 50.0), ("refit", 999.0)):
                p = root / "nonastreda/fold0/A1r/seed0" / f"{role}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(dict(dataset="nonastreda", architecture="A1r", life_s=1000.0, predictions={
                    "T1": rec([500.0], [500.0], [500.0 + mae], [500.0])})))
            with mock.patch.object(L, "FITS", root):
                inner = L.collect(outer=False)
                outer = L.collect(outer=True)
        self.assertEqual(inner[("nonastreda", "A1r")]["T1"][0]["neural"]["overall"], 50.0)
        self.assertEqual(outer[("nonastreda", "A1r")]["T1"][0]["neural"]["overall"], 999.0)

    def test_equal_tool_averages_tools_not_events(self):
        per_tool = {"A": [L.thirds_of(dict(y=[10.0] * 9, tau_s=[1.0] * 9, mean=[20.0] * 9, passage=[10.0] * 9), 11.0)],
                    "B": [L.thirds_of(dict(y=[10.0], tau_s=[1.0], mean=[40.0], passage=[10.0]), 11.0)]}
        r = L.equal_tool(per_tool)
        self.assertEqual(r["neural"]["overall"], 20.0)  # (10 + 30) / 2, not weighted by A's 9 events
        self.assertEqual(r["tools"], 2)


if __name__ == "__main__":
    unittest.main()
