"""Static checks of the SLURM job scripts and the places that submit them (no SLURM needed).

Slurm refuses a submission that mixes memory options of different kinds (--mem, --mem-per-cpu,
--mem-per-gpu), even when one comes from an #SBATCH directive and the other from the command line:
"sbatch: fatal: --mem, --mem-per-cpu, and --mem-per-gpu are mutually exclusive". A same-kind command
line option overrides the directive, which is the supported way to change memory per call.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MEM = re.compile(r"--(mem(?:-per-cpu|-per-gpu)?)=")
SCRIPT = re.compile(r"((?:slurm|tools/rca)/[\w.-]+\.sbatch)")


def directive_kinds(script):
    kinds = set()
    for line in (ROOT / script).read_text().splitlines():
        if line.startswith("#SBATCH"):
            kinds.update(MEM.findall(line))
    return kinds


def submit_calls():
    """(file, call text) for every sbatch call in the shell launchers and the RCA stager."""
    calls = []
    for sh in sorted((ROOT / "slurm").glob("*.sh")):
        text = re.sub(r"\\\n", " ", sh.read_text())
        calls += [(sh.name, line) for line in text.splitlines() if "sbatch" in line and SCRIPT.search(line)]
    for py in sorted((ROOT / "tools" / "rca").glob("*.py")):
        # the argument list ends at "]," or "])" (f-strings inside it may hold "rc['key']")
        calls += [(py.name, m.group(1)) for m in re.finditer(r"sbatch\(\[(.*?)\]\s*[,)]", py.read_text(), re.S)
                  if SCRIPT.search(m.group(1))]
    return calls


class SlurmMemoryOptions(unittest.TestCase):
    def test_each_script_declares_one_memory_kind(self):
        for script in sorted((ROOT / "slurm").glob("*.sbatch")):
            self.assertLessEqual(len(directive_kinds(script.relative_to(ROOT))), 1, script.name)

    def test_call_memory_option_matches_script_directive(self):
        calls = submit_calls()
        for launcher in ("run_all.sh", "stage.py"):
            self.assertTrue(any(w == launcher and "wp09.extract" in c for w, c in calls),
                            f"extraction submit call of {launcher} not found")
        for where, call in calls:
            script = SCRIPT.search(call).group(1)
            if not (ROOT / script).exists():
                continue
            given, declared = set(MEM.findall(call)), directive_kinds(script)
            if given and declared:
                self.assertEqual(given, declared, f"{where}: {sorted(given)} on the command line of {script}, "
                                 f"which declares {sorted(declared)}: sbatch refuses mixed memory options")


if __name__ == "__main__":
    unittest.main()
