"""IT-007: the LoRA wear sensor runs inside A1rw fits (so every run chain includes it), safely."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from wp09 import train, wear_sensor as WS


class SensorInFit(unittest.TestCase):
    def call(self, role="inner0", options=None, dev="cuda", env=None, run_role=None):
        warnings, calls = [], []

        def fake_run_role(ds, k, r, readings, pics, d, max_epochs, fixed_epochs=None, log=print):
            calls.append(dict(role=r, fixed_epochs=fixed_epochs))
            return dict(best_epoch=7, monitor_mae_um=9.0, validation_errors={}, wall_s=1.0)

        with mock.patch.dict(os.environ, env or {}, clear=False), \
                mock.patch.object(train.paths, "wear_readings", lambda ds: {"T1": {"T1R1/end": 30.0}}), \
                mock.patch.object(WS, "photos", lambda ds: {"T1": [("T1R1/end", None, None)]}), \
                mock.patch.object(WS, "role_scopes", lambda ds, k, r: (["T1"], ["T2"], ["T3"])), \
                mock.patch.object(WS, "refit_epochs", lambda ds, k: 11), \
                mock.patch.object(WS, "run_role", run_role or fake_run_role):
            out = train.maybe_run_sensor("nonastreda", 0, role, torch.device(dev),
                                         {"wear_sensor": True} if options is None else options,
                                         warnings.append, log=lambda m: None)
        return out, calls, warnings

    def test_only_when_the_architecture_asks(self):
        out, calls, _ = self.call(options={})
        self.assertIsNone(out)
        self.assertEqual(calls, [])

    def test_skipped_on_cpu_unless_enabled(self):
        out, calls, _ = self.call(dev="cpu", env={"P14_SENSOR_CPU": "0"})
        self.assertIn("skipped", out)
        self.assertEqual(calls, [])
        out, calls, _ = self.call(dev="cpu", env={"P14_SENSOR_CPU": "1"})
        self.assertEqual(out["best_epoch"], 7)

    def test_inner_trains_with_early_stopping_and_refit_uses_the_median_inner_epoch(self):
        _, calls, _ = self.call(role="inner2")
        self.assertEqual(calls, [dict(role="inner2", fixed_epochs=None)])
        _, calls, _ = self.call(role="refit")
        self.assertEqual(calls, [dict(role="refit", fixed_epochs=11)])

    def test_a_sensor_failure_never_fails_the_fit(self):
        def boom(*a, **k):
            raise RuntimeError("out of memory")
        out, _, warnings = self.call(run_role=boom)
        self.assertIn("error", out)
        self.assertTrue(any("wear sensor failed" in w for w in warnings))

    def test_refit_epochs_is_the_median_of_inner_sensors(self):
        with tempfile.TemporaryDirectory() as d:
            for i, ep in enumerate((3, 9, 5, 20)):
                p = Path(d) / "nonastreda/fold1" / f"inner{i}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(dict(best_epoch=ep)))
            with mock.patch.object(WS, "OUT", Path(d)):
                self.assertEqual(WS.refit_epochs("nonastreda", 1), 7)  # median(3, 5, 9, 20) = 7
                self.assertEqual(WS.refit_epochs("nonastreda", 4), WS.CFG["max_epochs"])  # no inner sensors

    def test_a1rw_is_registered_with_the_sensor(self):
        self.assertTrue(train.arch_spec("A1rw")[2].get("wear_sensor"))
        self.assertFalse(train.arch_spec("A1r")[2].get("wear_sensor", False))


if __name__ == "__main__":
    unittest.main()
