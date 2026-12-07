"""Write configs/wp09-freeze.json: hashes of every code file, protocol and input artifact a fit uses.

Fits refuse to run when anything listed here changes (wp09.train.check_freeze).
"""

import json

from wp01.acquire import sha, write_json
from wp02.data import ROOT
from . import paths

PACKAGES = ("wp01", "wp02", "wp03", "wp04", "wp05", "wp06", "wp07", "wp07_repair", "wp09")
CONFIGS = ("configs/wp09.json", "configs/encoders.json", "configs/real-multimodal-history.json",
           "configs/real-force-training.json", "configs/wp02.json", "configs/wp04.json", "configs/wp05.json",
           "configs/wp06.json", "configs/quality.yaml", "configs/outages.yaml", "configs/baseline.yaml")


def collect():
    code = {}
    for pkg in PACKAGES:
        for p in sorted((ROOT / pkg).rglob("*.py")):
            if "__pycache__" not in p.parts:
                code[str(p.relative_to(ROOT)).replace("\\", "/")] = sha(p)
    for c in CONFIGS:
        code[c] = sha(ROOT / c)
    art = {}
    rel = json.loads((ROOT / "artifacts/wp01/CURRENT.json").read_bytes())["release"]
    for name in ("artifacts/wp01/CURRENT.json", f"artifacts/wp01/releases/{rel}/release.json"):
        art[name] = sha(ROOT / name)
    for path, digest in paths.LABEL_OVERLAY.values():  # an active label set is a frozen input like the release
        art[str(path.relative_to(ROOT)).replace("\\", "/")] = digest
    cache = paths.descriptor_cache()
    for ds in paths.run_datasets():
        m = cache / ds / "manifest.json"
        art[str(m.relative_to(ROOT)).replace("\\", "/")] = sha(m)
        for u, h in json.loads(m.read_bytes())["sha256"].items():
            art[str((cache / ds / f"{u}.npz").relative_to(ROOT)).replace("\\", "/")] = h
    mm = paths.MULTIMODAL / "features"
    mmm = json.loads((mm / "manifest.json").read_bytes())
    art[str((mm / "manifest.json").relative_to(ROOT)).replace("\\", "/")] = sha(mm / "manifest.json")
    art[str((mm / "reports.npz").relative_to(ROOT)).replace("\\", "/")] = mmm["text_sha256"]
    for ds, tools in mmm["tools"].items():
        for u, rec in tools.items():
            art[str((mm / rec["file"]).relative_to(ROOT)).replace("\\", "/")] = rec["sha256"]
    mt = paths.MANTIS / "features"
    art[str((mt / "manifest.json").relative_to(ROOT)).replace("\\", "/")] = sha(mt / "manifest.json")
    for name, h in json.loads((mt / "manifest.json").read_bytes())["files"].items():
        art[str((mt / name).relative_to(ROOT)).replace("\\", "/")] = h
    return code, art


def main():
    code, art = collect()
    for p, h in art.items():  # every listed artifact must exist with its recorded hash now
        if sha(ROOT / p) != h:
            raise ValueError(f"Artifact differs from its manifest: {p}")
    # Content only: identical code, protocol and caches give an identical freeze hash.
    write_json(paths.FREEZE, dict(protocol="configs/wp09.json",
                                  code_sha256=code, artifact_sha256=art, outer_scores_read=0,
                                  note="Changing any listed file invalidates fits; re-freeze and rerun."))
    print(f"froze {len(code)} code/config files and {len(art)} artifacts -> {paths.FREEZE.name} {sha(paths.FREEZE)}")


if __name__ == "__main__":
    main()
