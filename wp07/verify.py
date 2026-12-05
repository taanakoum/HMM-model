"""Fail if the registered evidence dependencies changed; inspect the complete nested gate."""

import json
from wp01.acquire import sha
from wp06.run import ROOT
from wp07.audit import audit


def check_dependencies():
    for name, expected in json.loads(
        (ROOT / "configs/wp07-dependency-lock.json").read_bytes()
    ).items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"WP07 dependency changed: {name}")


if __name__ == "__main__":
    check_dependencies()
    audit()
    print("Development evidence verified; outer scoring remains sealed.")
