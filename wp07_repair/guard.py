"""Verify the development run identity before loading inputs or fitted parameters."""
import json
from importlib.metadata import version
from pathlib import Path
from wp01.acquire import sha

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs/wp07-repair-code-lock.json"

def verify():
    record = json.loads(LOCK.read_bytes())
    for name, expected in record["files"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Repair dependency changed: {name}")
    for name, expected in record["packages"].items():
        if version(name) != expected:
            raise ValueError(f"Repair runtime changed: {name}")
    return sha(LOCK)
