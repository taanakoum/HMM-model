"""RCA IT-010 (VLT-HMM M1): the read-only dataset audit (wp10.audit) counts folders and ids correctly and never writes
label or target values (only field names, vocabularies and endpoint kinds)."""
import json
import tempfile
import unittest
from pathlib import Path

from wp10 import audit


def fixture(root):
    raw = Path(root)
    for sub, ext in (("tool", ".jpg"), ("work", ".png")):
        (raw / sub).mkdir()
        for rid in ("T1R1B1", "T1R1B2", "T2R1B1"):
            (raw / sub / f"{rid}{ext}").write_bytes(b"x")
    (raw / "tool" / "notes.txt").write_bytes(b"x")
    (raw / "labels.csv").write_text("id,image_label,tool_label\nT1R1B1.jpg,sharp,a\nT1R1B2.jpg,dulled,a\n"
                                    "T2R1B1.jpg,used,b\n")
    (raw / "labels_reg.csv").write_text("id,gaps,flank_wear,overhang\nT1R1B1.jpg,1.5,123.25,7\n"
                                        "T1R1B2.jpg,2.5,987.75,8\nT2R1B1.jpg,,456.5,9\n")
    return raw


class Audit(unittest.TestCase):
    def test_folder_scan_counts_ids_per_tool_and_flags_unparsed_names(self):
        with tempfile.TemporaryDirectory() as d:
            out = audit.raw_files(fixture(d))
        tool = out["folders"]["tool"]
        self.assertEqual(tool["files"], 4)
        self.assertEqual(tool["per_tool"], {"T1": 2, "T2": 1})
        self.assertEqual(tool["unparsed"], ["notes.txt"])
        self.assertFalse(out["folders_share_identical_id_sets"])  # notes.txt only in tool/

    def test_labels_section_writes_no_label_values(self):
        with tempfile.TemporaryDirectory() as d:
            out = audit.labels(fixture(d))
        text = json.dumps(out)
        for value in ("123.25", "987.75", "456.5", "1.5", "2.5"):
            self.assertNotIn(value, text)  # wear measurements never appear
        self.assertEqual(out["labels_reg_csv"]["column_summaries"]["gaps"], dict(numeric=2, missing=1))
        self.assertEqual(out["labels_csv"]["tools_with_dulled"], ["T1"])

    def test_failing_section_is_recorded_not_raised(self):
        out = {}
        audit.section(out, "x", lambda: 1 / 0)
        self.assertIn("ZeroDivisionError", out["x"]["error"])


if __name__ == "__main__":
    unittest.main()
