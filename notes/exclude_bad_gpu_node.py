"""Exclude bad GPU nodes from RCA GPU jobs (user-applied: rca.config.json and tools/rca are protected from the agent).

ruche-gpu16 failed with "CUDA unknown error" in IT-009 (2026-12-06, run IT-009-proxy-cb60d87-1206-155221) and in
IT-018 (run IT-018-proxy-630517e-1206-205254, 2 of 3 elements). This adds `ruche.exclude_nodes` to rca.config.json and
makes tools/rca/stage.py pass `--exclude=<nodes>` to every GPU job (proxy/smoke/replay array, full array, gpucheck).

    ! python3 notes/exclude_bad_gpu_node.py            # add ruche-gpu16
    ! python3 notes/exclude_bad_gpu_node.py ruche-gpuNN # add another node later

Idempotent; prints what changed. Remove a node by editing rca.config.json ruche.exclude_nodes.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
nodes = sys.argv[1:] or ["ruche-gpu16"]

cfg_path = ROOT / "rca.config.json"
cfg = json.loads(cfg_path.read_text())
have = cfg["ruche"].setdefault("exclude_nodes", [])
added = [n for n in nodes if n not in have]
have.extend(added)
cfg_path.write_text(json.dumps(cfg, indent=1) + "\n")
print(f"rca.config.json ruche.exclude_nodes = {have}" + (f" (added {added})" if added else " (unchanged)"))

stage = ROOT / "tools/rca/stage.py"
s = stage.read_text()
if "exclude_nodes" in s:
    print("tools/rca/stage.py already passes --exclude")
else:
    edits = [
        ('    train_dep = after_prep\n',
         '    train_dep = after_prep\n'
         '    gpu_exclude = ([f"--exclude={\',\'.join(rc[\'exclude_nodes\'])}"] if rc.get("exclude_nodes") else [])\n'),
        ('C.sbatch([*acct, f"--job-name={prefix}-gpucheck", "slurm/gpu_check.sbatch"]',
         'C.sbatch([*acct, *gpu_exclude, f"--job-name={prefix}-gpucheck", "slurm/gpu_check.sbatch"]'),
        ('f"--job-name={prefix}-full", f"--partition={part}", f"--time={tlimit}",',
         'f"--job-name={prefix}-full", f"--partition={part}", f"--time={tlimit}", *gpu_exclude,'),
        ('res = ([f"--partition={part}", "--gres=gpu:1", "--cpus-per-task=8", "--mem-per-cpu=4G"] if device == "cuda"',
         'res = ([f"--partition={part}", "--gres=gpu:1", "--cpus-per-task=8", "--mem-per-cpu=4G", *gpu_exclude]\n'
         '               if device == "cuda"'),
    ]
    for old, new in edits:
        if s.count(old) != 1:
            raise SystemExit(f"stage.py changed; edit by hand. Not found exactly once: {old[:70]!r}")
        s = s.replace(old, new)
    if "rc = " not in s.split("train_dep = after_prep")[0] and "rc[" not in s.split("train_dep = after_prep")[0]:
        raise SystemExit("stage.py has no `rc` (ruche config) in scope before train_dep; edit by hand")
    compile(s, str(stage), "exec")  # syntax check before writing
    stage.write_text(s)
    print("tools/rca/stage.py: GPU jobs now get --exclude from rca.config.json ruche.exclude_nodes")
