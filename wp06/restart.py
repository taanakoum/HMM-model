"""Reconstruct each interrupted optimizer run in a clean CPU process."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import torch
from wp01.acquire import write_json, sha
from .run import OUT, ROOT


def main():
    reference = json.loads((OUT / "result.json").read_bytes())
    expected = torch.load(OUT / "selected.pt", weights_only=True)
    record = {}
    with tempfile.TemporaryDirectory() as tmp:
        for phase in ("hmm", "expert", "joint"):
            path = OUT / (phase + "-resume.pt")
            dest = Path(tmp) / phase
            command = [
                sys.executable,
                "-B",
                "-m",
                "wp06.run",
                "--resume",
                str(path),
                "--output",
                str(dest),
            ]
            subprocess.run(command, cwd=ROOT, check=True)
            run = json.loads((dest / "result.json").read_bytes())
            for key in ("history", "rows", "parity", "resume_checks", "gate"):
                if run[key] != reference[key]:
                    raise AssertionError((phase, key))
            actual = torch.load(dest / "selected.pt", weights_only=True)
            for k, v in expected.items():
                if torch.is_tensor(v):
                    torch.testing.assert_close(v, actual[k], rtol=0, atol=0)
                elif v != actual[k]:
                    raise AssertionError(k)
            record[phase] = dict(checkpoint_sha256=sha(path), exact=True)
        bad = torch.load(path, weights_only=True)
        bad["identity"]["map"] = "mismatch"
        path = Path(tmp) / "incompatible.pt"
        torch.save(bad, path)
        check = subprocess.run(
            [
                *command[: command.index("--resume") + 1],
                str(path),
                "--output",
                str(Path(tmp) / "invalid"),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert check.returncode and "Incompatible checkpoint" in check.stderr
    write_json(
        OUT / "restart-audit.json",
        dict(
            phases=record, incompatible_rejected=True, weights=sha(OUT / "selected.pt")
        ),
    )


if __name__ == "__main__":
    main()
