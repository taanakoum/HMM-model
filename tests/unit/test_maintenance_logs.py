"""RCA IT-011 (VLT-HMM M1b, spec §46.6): synthetic maintenance-log generator (wp10.text.logs) and its Nonastreda adapter
(wp10.text.build). Leakage rules by construction and by test."""
import ast
import json
import random
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from wp10.text import build, logs


def fake_tool(n_pass=30, seed=1, wear=0.02):
    """Nonastreda-shaped stream: each pass end is followed by an inspection photo, except the last pass."""
    rng = random.Random(seed)
    ev, tau, i = [], 0.0, 0
    for p in range(n_pass):
        tau += rng.uniform(80, 120)
        copied = rng.random() < 0.2
        g = 1 + wear * p
        ev.append(dict(event=i, event_id=f"X/p{p}/end", kind="pass_end", tau_s=tau, operation=p + 1,
                       force_present=not copied, force_copied=copied,
                       rms_axes=None if copied else [b * g * rng.uniform(0.97, 1.03) for b in (100, 40, 20)]))
        i += 1
        if p < n_pass - 1:
            ev.append(dict(event=i, event_id=f"X/p{p}/image", kind="inspection", tau_s=tau, operation=p + 1,
                           force_present=False, force_copied=False, rms_axes=None))
            i += 1
    return ev


def texts(entries):
    return [s["text"] for e in entries for s in e["segments"]]


class Generator(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(logs.generate(fake_tool(), "T3", 0), logs.generate(fake_tool(), "T3", 0))
        self.assertNotEqual(logs.generate(fake_tool(), "T3", 0), logs.generate(fake_tool(), "T3", 1))

    def test_prefix_invariant(self):
        ev = fake_tool()
        for variant in logs.VARIANTS:
            full = logs.generate(ev, "T3", 0, variant=variant)
            for cut in (1, 5, 17, 30, 45):
                pre = logs.generate(ev[:cut], "T3", 0, variant=variant)
                self.assertEqual(pre, [x for x in full if x["written_at_event"] < cut])

    def test_future_events_cannot_change_earlier_entries(self):
        a, b = fake_tool(), fake_tool()
        for e in b[40:]:  # change only the future: much stronger wear, different exposure
            e["tau_s"] += 5000.0
            if e["rms_axes"]:
                e["rms_axes"] = [10 * x for x in e["rms_axes"]]
        ea = [x for x in logs.generate(a, "T3", 0) if x["written_at_event"] < 40]
        eb = [x for x in logs.generate(b, "T3", 0) if x["written_at_event"] < 40]
        self.assertEqual(ea, eb)

    def test_forbidden_and_unlisted_fields_rejected(self):
        for field in ("rul", "endpoint_s", "dulled", "tool", "fold", "flank_wear", "n_events"):
            ev = fake_tool()
            ev[3][field] = 1
            with self.assertRaises(ValueError):
                logs.generate(ev, "T3", 0)
        ev = fake_tool()
        ev[2]["photo_path"] = "x"
        with self.assertRaises(ValueError):
            logs.generate(ev, "T3", 0)

    def test_no_tool_identifier_and_all_tagged(self):
        for tool in ("T1", "T10", "T7", "Set07"):
            for ent in logs.generate(fake_tool(), tool, 0):
                for s in ent["segments"]:
                    self.assertIn(s["tag"], logs.TAGS)
                    self.assertNotIn(tool.lower(), s["text"].lower())
                    self.assertIsNone(re.search(r"\bT\d+\b|\bset\s*\d+|\btool\s*\d+", s["text"], re.I))
                    self.assertNotIn("%", s["text"])  # never relative to the lifetime

    def test_variants_share_timing_and_differ_only_in_content(self):
        ev = fake_tool()
        out = {v: logs.generate(ev, "T3", 0, variant=v) for v in logs.VARIANTS}
        keys = {v: [(e["event"], e["written_at_event"]) for e in out[v]] for v in out}
        self.assertEqual(keys["full"], keys["noforce"])
        self.assertEqual(keys["full"], keys["null"])
        self.assertFalse(any(s["tag"] == "force" for e in out["noforce"] for s in e["segments"]))
        self.assertTrue(all(e["segments"] == [] for e in out["null"]))
        strip = [[s for s in e["segments"] if s["tag"] != "force"] for e in out["full"]]
        self.assertEqual(strip, [e["segments"] for e in out["noforce"]])
        self.assertTrue(any(s["tag"] == "force" for e in out["full"] for s in e["segments"]))

    def test_every_inspection_gets_an_entry_and_entries_are_never_early(self):
        ev = fake_tool()
        ents = logs.generate(ev, "T3", 0)
        insp = {e["event"] for e in ev if e["kind"] == "inspection"}
        self.assertLessEqual(insp, {x["event"] for x in ents})
        for ent in ents:
            self.assertGreaterEqual(ent["written_at_event"], ent["event"])

    def test_inspection_segment_types_do_not_depend_on_the_tool_state(self):
        """Final vs non-final inspections, and worn vs unworn tools: same segment-type distribution (no force tag)."""
        def types(wear, seed):
            ev = fake_tool(40, seed, wear)
            kinds = {e["event"]: e["kind"] for e in ev}
            ents = [x for x in logs.generate(ev, f"K{seed}", 0) if kinds[x["event"]] == "inspection"]
            return ents
        for wear in (0.0, 0.05):
            ents = [x for s in range(20) for x in types(wear, s)]
            self.assertFalse(any(s["tag"] == "force" for x in ents for s in x["segments"]))
            self.assertTrue(all(x["segments"][0]["tag"] == "process" for x in ents))
        last = [types(0.05, s)[-1] for s in range(40)]
        rest = [x for s in range(40) for x in types(0.05, s)[:-1]]
        frac = lambda es, tag: sum(any(g["tag"] == tag for g in x["segments"]) for x in es) / len(es)  # noqa: E731
        for tag in ("maint", "process"):
            self.assertLess(abs(frac(last, tag) - frac(rest, tag)), 0.25)

    def test_current_event_is_not_in_its_own_reference(self):
        """First force pass has no reference: no force sentence. A pass at op <= 4 is compared with earlier ones only."""
        ev = fake_tool()
        ents = logs.generate(ev, "T3", 0, cfg=dict(force_omit_p=0.0, skip_p=0.0, late_p=0.0))
        first = next(e for e in ev if e["force_present"])
        ent = next(x for x in ents if x["event"] == first["event"])
        self.assertFalse(any(s["tag"] == "force" for s in ent["segments"]))
        self.assertEqual(logs.force_level([100, 40, 20], [[100, 40, 20]]), 0)
        self.assertEqual(logs.force_level([130, 52, 26], [[100, 40, 20]]), 2)
        self.assertEqual(logs.force_level([90, 36, 18], [[100, 40, 20]]), -1)
        self.assertIsNone(logs.force_level([None, None, None], [[100, 40, 20]]))

    def test_replay_withdraws_force_segments_only(self):
        ents = logs.generate(fake_tool(), "T3", 0)
        ent = next(x for x in ents if any(s["tag"] == "force" for s in x["segments"]))
        kept = logs.text(ent, drop=("force", "visual"))
        for s in ent["segments"]:
            (self.assertNotIn if s["tag"] == "force" else self.assertIn)(s["text"], kept)

    def test_generator_imports_stdlib_only(self):
        tree = ast.parse(Path(logs.__file__).read_text())
        imports = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imports |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertLessEqual(imports, {"hashlib", "math", "random"})


class Adapter(unittest.TestCase):
    def test_adapter_reads_no_labels_targets_folds_or_scoring(self):
        src = Path(build.__file__).read_text()
        tree = ast.parse(src)
        mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        mods |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        for bad in ("wp09.train", "wp09.score", "wp09.recompute", "wp02.probes"):
            self.assertNotIn(bad, mods)
        strings = _code_strings(tree)
        for bad in ("targets.json", "labels.csv", "labels_reg", "folds.json", "rul_s", "endpoint", "tails"):
            self.assertNotIn(bad, strings)

    def test_stream_events_use_only_allowed_fields(self):
        rel = [dict(event_id="T9R1B1/end", kind="pass_end", tau_s=90.0, operation=1, source_id="T9R1B1", tool="T9",
                    rul_s=1000.0, source_hash="h", dt_s=90.0),
               dict(event_id="T9R1B1/image", kind="inspection", tau_s=90.0, operation=1, source_id="tool/T9R1B1.jpg",
                    tool="T9", source_hash="h", dt_s=0.0),
               dict(event_id="T9R1B2/end", kind="pass_end", tau_s=180.0, operation=2, source_id=None, tool="T9",
                    source_hash=None, dt_s=90.0)]
        ev = build.stream_events(rel, {"T9R1B1/end": [100.0, 40.0, 20.0]})
        for e in ev:
            self.assertLessEqual(set(e), logs.ALLOWED_FIELDS)
        self.assertTrue(ev[0]["force_present"] and not ev[0]["force_copied"])
        self.assertTrue(ev[2]["force_copied"] and not ev[2]["force_present"] and ev[2]["rms_axes"] is None)
        r = build.rms_from_log([4.605170185988091, float("nan"), 0.0])
        self.assertAlmostEqual(r[0], 100.0, places=4)
        self.assertIsNone(r[1])
        self.assertAlmostEqual(r[2], 1.0 - 1e-6, places=12)  # log value 0 means rms + 1e-6 = 1

    def test_build_writes_all_variants_with_metadata(self):
        rel = [dict(event_id=e["event_id"], kind=e["kind"], tau_s=e["tau_s"], operation=e["operation"],
                    source_id=None if e["force_copied"] else ("s" if e["kind"] == "pass_end" else "img"), tool="T4")
               for e in fake_tool()]
        rms = {e["event_id"]: e["rms_axes"] for e in fake_tool() if e["rms_axes"]}
        with tempfile.TemporaryDirectory() as d:
            meta = build.build({"T4": rel}, {"T4": rms}, out=Path(d))
            for v in logs.VARIANTS:
                lines = (Path(d) / "nonastreda" / v / "T4.jsonl").read_text().splitlines()
                recs = [json.loads(x) for x in lines]
                self.assertTrue(recs and all(r["generator"] == logs.VERSION for r in recs))
                self.assertTrue(all(r["availability_tau_s"] >= rel[r["event"]]["tau_s"] for r in recs))
            sample = (Path(d) / "nonastreda" / "sample.md").read_text()
        self.assertEqual(meta["tools"]["T4"]["inspection_entries"], meta["tools"]["T4"]["inspections"])
        self.assertIn("simulated", sample)
        self.assertEqual(Counter(json.loads(x)["variant"] for x in lines), Counter({"null": len(lines)}))


def _code_strings(tree):
    """String constants of the module except docstrings."""
    doc = {id(n.body[0].value) for n in ast.walk(tree)
           if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
           and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    return " ".join(n.value for n in ast.walk(tree)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc)


if __name__ == "__main__":
    unittest.main()
