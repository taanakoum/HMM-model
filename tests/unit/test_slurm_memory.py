"""IT-000 (RCA loop, infrastructure): sbatch refuses a --mem option next to a --mem-per-cpu / --mem-per-gpu
directive ("--mem, --mem-per-cpu, and --mem-per-gpu are mutually exclusive"), so every batch script that a
submitter calls with --mem must declare its memory per job. tools/rca/stage.py and slurm/run_all.sh submit the
extraction as `--mem=32G slurm/cpu.sbatch ...`; with `#SBATCH --mem-per-cpu=4G` in cpu.sbatch the submission failed
before any job ran (run IT-000-full-b145ed2-1208-004131)."""

import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SUBMITTERS = ["tools/rca/stage.py", "slurm/run_all.sh", "slurm/submit_wp09.sh"]
SCRIPT = re.compile(r"((?:slurm|tools/rca)/[\w.-]+\.sbatch)")


def scripts_called_with_mem():
    """Batch scripts whose submission carries a --mem= option (the next script named after it, same command)."""
    found = set()
    for rel in SUBMITTERS:
        path = ROOT / rel
        if not path.exists():
            continue
        text = path.read_text()
        for m in re.finditer(r"--mem=", text):
            nxt = SCRIPT.search(text, m.end(), m.end() + 400)
            if nxt:
                found.add(nxt.group(1))
    return found


class SlurmMemory(unittest.TestCase):
    def test_extraction_submission_is_found(self):
        self.assertIn("slurm/cpu.sbatch", scripts_called_with_mem())

    def test_no_per_cpu_memory_where_callers_pass_mem(self):
        for rel in sorted(scripts_called_with_mem()):
            directives = [ln for ln in (ROOT / rel).read_text().splitlines() if ln.startswith("#SBATCH")]
            bad = [ln for ln in directives if re.search(r"--mem-per-(cpu|gpu)\b", ln)]
            self.assertEqual(bad, [], f"{rel} is submitted with --mem but declares {bad}")
            self.assertTrue(any(re.search(r"--mem=\d", ln) for ln in directives),
                            f"{rel} must declare its default memory per job (--mem=...)")


if __name__ == "__main__":
    unittest.main()
