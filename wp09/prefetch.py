"""Download the three pinned encoders into $HF_HOME (Ruche LOGIN node only; compute nodes are offline).

  source slurm/env.sh && python -B -m wp09.prefetch

Downloads exactly the files listed in configs/encoders.json at the pinned commit, then verifies every
file against the audited SHA-256. Re-running is cheap: cached files are reused.
"""

import json
import os
import sys

from . import paths


def main():
    if os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Run prefetch on the login node: compute nodes have no internet access.")
    os.environ.pop("HF_HUB_OFFLINE", None)
    from huggingface_hub import hf_hub_download

    spec = json.loads(paths.ENCODERS.read_bytes())["encoders"]
    for kind, e in spec.items():
        for name in e["files"]:
            hf_hub_download(repo_id=e["repo"], filename=name, revision=e["revision"],
                            cache_dir=os.environ.get("HF_HUB_CACHE"))
        folder = paths.hub_snapshot(kind)  # raises unless every file matches the audited bytes
        print(f"{kind}: {e['repo']}@{e['revision'][:12]} verified ({len(e['files'])} files) -> {folder}", flush=True)
    print("all encoders present and verified")


if __name__ == "__main__":
    sys.exit(main())
