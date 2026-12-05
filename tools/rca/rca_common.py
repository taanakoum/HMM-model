"""Shared helpers for the RCA loop tools (stdlib only, so they run on the Ruche login node
with the system python3 and inside jobs with the p14 env).

Layout
  <repo>/rca.config.json        settings (runs root, budgets, decision thresholds, invariants)
  <repo>/RCA_LOG.md             human ledger, rendered by ledger.py (never edit by hand)
  <repo>/.rca/ledger.json       machine ledger (source of truth for RCA_LOG.md)
  <repo>/.rca/runtime.json      hook/runtime state (brief read, edits, stop-gate counter)
  <repo>/.rca/runs/<run_id>/    meta.json, timeline.jsonl, metrics.json, test_metrics.json (milestones)
  <runs_root>/<run_id>/         immutable code snapshot on Ruche where the run executes
"""

import datetime as _dt
import fnmatch
import hashlib
import json
import os
import re
import shlex
import subprocess
from pathlib import Path

TAXONOMY = {
    "PIPELINE_BUG": "silent implementation error (labels/clock/indices/masks/eval path)",
    "DATA_PREPROCESSING": "descriptors, scaling, copied recordings, gap-aware clock, quality flags",
    "ENCODING": "frozen-encoder tokens, adapters/projections, condition or reference encoding (A1r)",
    "SPLIT_CV": "outer/inner/monitor split, early-stopping signal, refit epoch rule, leakage",
    "UNDERFITTING": "cannot fit training tools / cannot beat elapsed life even in-sample",
    "OVERFITTING": "memorises training tools (generalization ratio, monitor rise)",
    "TRAINING_SETUP": "phases, optimizer, schedule, clipping, batch of tools, init, determinism",
    "HYPERPARAMETERS": "learning rates, ceilings, patience, dropout, weight decay, regularisers",
    "ARCHITECTURE": "HMM structure (stages/regimes/rates/emissions), heads, observation map",
    "FUSION": "gate/F1 interaction, modality dominance or absence, history/staleness handling",
    "ADAPTATION": "between-tool offsets / identifiability, per-tool calibration, domain shift",
    "CALIBRATION_UNCERTAINTY": "interval scale, coverage, NLL, warning thresholds",
    "EVALUATION": "metric definition or scoring path (read-only here: escalate, never patch)",
    "DATA_LIMITED": "error floor from too few lifetimes or label/endpoint noise (learning curve)",
    "INFRASTRUCTURE": "Ruche/env/device/numerics/nondeterminism/freeze/caches",
    "INSTRUMENTATION": "adding measurement only; no behavioural change",
    "CALIBRATION_RUN": "proxy calibration (noise floor, fold subset, cost)",
    "BASELINE": "running the current registered model unchanged",
    "OTHER": "anything else; explain",
}
DECISIONS = ("accepted", "rejected", "inconclusive", "reverted", "superseded")


def now():
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def repo_root(start=None):
    env = os.environ.get("CLAUDE_PROJECT_DIR")
    if env and (Path(env) / "rca.config.json").exists():
        return Path(env)
    p = Path(start or os.getcwd()).resolve()
    for q in [p, *p.parents]:
        if (q / "rca.config.json").exists():
            return q
    raise SystemExit("rca.config.json not found: run from the repository root")


ROOT = None


def root():
    global ROOT
    if ROOT is None:
        ROOT = repo_root()
    return ROOT


def rca_dir():
    d = root() / ".rca"
    d.mkdir(exist_ok=True)
    return d


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with path.open("r", encoding="utf8") as f:
        return json.load(f)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(data, f, indent=1, sort_keys=False, default=str)
        f.write("\n")
    tmp.replace(path)


def append_jsonl(path, rec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config():
    c = load_json(root() / "rca.config.json")
    if c is None:
        raise SystemExit("rca.config.json missing")
    return c


def expand(s):
    return os.path.expandvars(os.path.expanduser(s))


def runs_root():
    return Path(expand(config()["ruche"]["runs_root"]))


def match_any(rel, globs):
    rel = rel.replace("\\", "/")
    for g in globs:
        if fnmatch.fnmatch(rel, g) or (g.endswith("/**") and (rel == g[:-3] or rel.startswith(g[:-2]))):
            return True
    return False


def rel_to_root(path):
    try:
        return str(Path(path).resolve().relative_to(root().resolve())).replace("\\", "/")
    except ValueError:
        return None


# ---------------------------------------------------------------- ledger / runtime / runs

def ledger_path():
    return rca_dir() / "ledger.json"


def ledger():
    return load_json(ledger_path(), None)


def runtime():
    return load_json(rca_dir() / "runtime.json", {"brief_sha": None, "edits": {}, "stop_blocks": 0})


def save_runtime(rt):
    save_json(rca_dir() / "runtime.json", rt)


def ledger_sha():
    p = ledger_path()
    return sha256_file(p) if p.exists() else None


def current_iteration(led=None):
    led = led if led is not None else ledger()
    if not led:
        return None
    for it in reversed(led["iterations"]):
        if it["status"] not in ("closed",):
            return it
    return None


def run_dir_meta(run_id):
    return rca_dir() / "runs" / run_id


def run_meta(run_id):
    return load_json(run_dir_meta(run_id) / "meta.json")


def all_runs():
    d = rca_dir() / "runs"
    out = []
    if d.exists():
        for p in sorted(d.iterdir()):
            m = load_json(p / "meta.json")
            if m:
                out.append(m)
    return out


ACTIVE = ("staged", "submitted", "running")


def active_runs():
    return [m for m in all_runs() if m.get("status") in ACTIVE]


# ---------------------------------------------------------------- shell / git / slurm

def sh(cmd, cwd=None, check=True, capture=True, timeout=600):
    r = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str), text=True,
                       capture_output=capture, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}\n{r.stdout}\n{r.stderr}")
    return r.stdout.strip() if capture else ""


def git(*args, cwd=None, check=True):
    return sh(["git", *args], cwd=cwd or root(), check=check)


def head_commit():
    return git("rev-parse", "HEAD")


def dirty_guarded():
    """Uncommitted changes to files the pipeline reads (guarded globs)."""
    c = config()
    out = git("status", "--porcelain", "--untracked-files=all")
    bad = []
    for line in out.splitlines():
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        if "__pycache__" in path or path.endswith(".pyc"):
            continue
        if match_any(path, c["paths"]["guarded_globs"]) and not match_any(path, c["paths"]["free_globs"]):
            bad.append(path)
    return bad


def have_slurm():
    return subprocess.run("command -v sbatch", shell=True, capture_output=True).returncode == 0


def sbatch(args, cwd):
    """Submit with --parsable; returns the job id."""
    out = sh(["sbatch", "--parsable", *args], cwd=cwd)
    return out.split(";")[0].strip()


def squeue_states(job_ids):
    """{job_id_or_array_task: (state, elapsed, timelimit, reason/node)} for jobs still in the queue."""
    if not job_ids:
        return {}
    r = subprocess.run(["squeue", "-h", "-j", ",".join(job_ids), "-o", "%i|%T|%M|%l|%R"],
                       capture_output=True, text=True)
    out = {}
    for line in r.stdout.splitlines():
        parts = line.split("|")
        if len(parts) == 5:
            out[parts[0]] = tuple(parts[1:])
    return out


def sacct_rows(job_ids):
    """Finished/running accounting rows: JobID, JobName, State, ExitCode, Submit, Start, End, Elapsed,
    ElapsedRaw (s), AllocTRES, NodeList, Timelimit."""
    if not job_ids:
        return []
    fields = "JobID,JobName%40,State,ExitCode,Submit,Start,End,Elapsed,ElapsedRaw,AllocTRES%80,NodeList,Timelimit"
    r = subprocess.run(["sacct", "-n", "-P", "-X", "-j", ",".join(job_ids), "-o", fields],
                       capture_output=True, text=True)
    keys = [f.split("%")[0] for f in fields.split(",")]
    return [dict(zip(keys, line.split("|"))) for line in r.stdout.splitlines() if line.strip()]


def gpus_in_tres(tres):
    m = re.search(r"gres/gpu(?::[\w-]+)?=(\d+)", tres or "")
    return int(m.group(1)) if m else 0


def parse_slurm_time(s):
    """'1-02:03:04', '02:03:04', '03:04' -> seconds."""
    if not s or s in ("UNLIMITED", "INVALID", "Partition_Limit"):
        return None
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    parts = [int(float(x)) for x in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, sec = parts[-3:]
    return days * 86400 + h * 3600 + m * 60 + sec


def quote(s):
    return shlex.quote(str(s))
