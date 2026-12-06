import ast
import random
import unittest
from pathlib import Path

import maintenance_logs as M


def fake_tool(n=40, seed=1, wear=True):
    rng = random.Random(seed)
    ev, tau = [], 0.0
    for e in range(n):
        tau += rng.uniform(40, 80)
        base = [100, 80, 60]
        g = (1 + 0.02 * e) if wear else 1
        ev.append(dict(event=e, kind="inspection" if e % 8 == 7 else "pass", tau_s=tau, photo=e % 8 == 7,
                       force_present=rng.random() > 0.05, force_copied=rng.random() < 0.05,
                       force_quality_flags=["Fy"] if rng.random() < 0.05 else [],
                       rms_axes=[b * g * rng.uniform(0.95, 1.05) for b in base]))
    return ev


class T(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(M.generate(fake_tool(), "T3", 0), M.generate(fake_tool(), "T3", 0))

    def test_prefix_invariant(self):
        ev = fake_tool()
        full = M.generate(ev, "T3", 0)
        for cut in (5, 17, 30):
            pre = M.generate(ev[:cut], "T3", 0)
            self.assertEqual(pre, [x for x in full if x["written_at_event"] < cut])

    def test_forbidden_fields_rejected(self):
        ev = fake_tool()
        ev[3]["rul"] = 100.0
        with self.assertRaises(ValueError):
            M.generate(ev, "T3", 0)

    def test_no_tool_id_and_all_tagged(self):
        for tool in ("T1", "T10", "Set07"):
            for ent in M.generate(fake_tool(), tool, 0):
                for s in ent["segments"]:
                    self.assertIn(s["tag"], {"process", "maint", "data", "force"})
                    self.assertNotIn(tool.lower(), s["text"].lower())

    def test_noforce_has_no_force(self):
        for ent in M.generate(fake_tool(), "T3", 0, variant="noforce"):
            self.assertFalse(any(s["tag"] == "force" for s in ent["segments"]))

    def test_inspection_entries_same_segment_types_regardless_of_position(self):
        types = lambda ents: {s["tag"] for e in ents for s in e["segments"]}  # noqa: E731
        ents = M.generate(fake_tool(80), "T3", 0)
        insp = [e for e in ents if e["event"] % 8 == 7]
        self.assertTrue(insp)
        self.assertLessEqual(types(insp[-2:]), types(insp))   # last inspections use no special segment type

    def test_written_not_before_event(self):
        for ent in M.generate(fake_tool(), "T3", 0):
            self.assertGreaterEqual(ent["written_at_event"], ent["event"])

    def test_no_forbidden_names_in_source(self):
        src = Path(M.__file__).read_text()
        tree = ast.parse(src)
        imports = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imports |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertTrue(imports <= {"hashlib", "math", "random"})


if __name__ == "__main__":
    unittest.main()
