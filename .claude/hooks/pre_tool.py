"""PreToolUse guard for the RCA loop (Edit, Write, NotebookEdit, Read, Grep, Glob, Bash).

Enforces: code changes only inside an open iteration; protected files (scoring, release, hooks, tools, config,
historical ledgers) never edited; append-only project ledgers; ledger files only through ledger.py; outer-test labels
unreadable outside a milestone; no compute on the login node; SLURM only through tools/rca; no history rewriting;
pushes only through publish.py; no AI attribution in commits; deletions of run data only through prune.py;
the Python environment is an invariant (no installs)."""

import os
import re
import shlex
from pathlib import Path

from _lib import PROJECT, common, deny, milestone_open, read_input, safe

MAX_FILES = 8
LABEL_RE = re.compile(r"refit\.json|score/test\.json|test_metrics\.json|rca_test_metrics\.json|score/recompute\.json|"
                      r"score/studies\.json|score/adaptation\.json|score/diagnostics\.(md|json)|wp09/studies/|"
                      r"keep/diagnostics")
SECRET_RE = re.compile(r"(^|/)\.ssh/|\.pem$|id_rsa|id_ed25519|\.netrc$|credentials|token", re.I)
TOOLS_CALL = re.compile(r"^\s*(cd\s+\S+\s*&&\s*)?(python3?|bash)\s+(-\S+\s+)*tools/rca/[\w./-]+")


def rel(C, p):
    try:
        return str(Path(p).resolve().relative_to(PROJECT.resolve())).replace("\\", "/")
    except (ValueError, OSError):
        return None


def in_runs_root(C, p):
    try:
        return Path(p).resolve().is_relative_to(C.runs_root().resolve())
    except (OSError, ValueError, AttributeError):
        return False


def classify(C, r):
    P = C.config()["paths"]
    for k in ("protected_globs", "ledger_managed_globs", "label_bearing_globs", "append_only_globs", "free_globs",
              "guarded_globs"):
        if C.match_any(r, P[k]):
            return k.replace("_globs", "")
    return "other"


def check_edit(C, tool, ti):
    p = ti.get("file_path") or ti.get("notebook_path") or ""
    if not p:
        return
    name = os.path.basename(p)
    if name in (".bashrc", ".bash_profile", ".profile") or p.endswith("/.conda/environments.txt"):
        deny("Ruche forbids editing ~/.bashrc and shell profiles (RUCHE_RUNBOOK.md §15).")
    if in_runs_root(C, p):
        deny(f"{p} is inside an RCA run snapshot: snapshots are immutable evidence. Change the repository, commit, "
             "and stage a new run.")
    r = rel(C, p)
    if r is None:
        return
    kind = classify(C, r)
    if kind == "protected":
        deny(f"{r} is protected (scoring/release/hooks/tools/config/historical ledgers/contract). Only the user edits it. "
             "If you believe it is wrong, record it: ledger.py ask add --question ... --why ...")
    if kind == "ledger_managed":
        deny(f"{r} is written only by tools/rca/ledger.py (and the other tools/rca scripts). Use the ledger commands.")
    if kind == "label_bearing":
        deny(f"{r} holds outer-test labels or results; never write it.")
    if kind == "append_only":
        if tool == "Write" and (PROJECT / r).exists():
            deny(f"{r} is an append-only project ledger: use Edit to add a dated entry, never rewrite it.")
        if tool == "Edit" and ti.get("old_string", "") not in ti.get("new_string", ""):
            deny(f"{r} is append-only: an Edit must keep old_string intact inside new_string (insertions only). "
                 "Corrections go in a new dated entry.")
        return
    if kind == "guarded":
        it = C.current_iteration()
        if not it or it["status"] != "patching":
            deny(f"{r} is pipeline code/config. Edit it only inside an open iteration in status 'patching': "
                 "`python3 tools/rca/ledger.py brief`, then `ledger.py open --title ... --class ... --hypothesis ... "
                 "--evidence ... --prediction ... --plan ...`. (Iteration now: "
                 f"{(it or {}).get('id', 'none')} {(it or {}).get('status', '')})")
        rt = C.runtime()
        files = set(rt.get("edits", {}).get(it["id"], []))
        if r not in files and len(files) >= MAX_FILES and not it.get("wide"):
            deny(f"{it['id']} already touches {len(files)} files ({sorted(files)}). One logical change per iteration: "
                 "split it, or justify a pipeline-wide change with `ledger.py widen --why ...`.")


def check_read(C, tool, ti):
    targets = [ti.get("file_path"), ti.get("path"), ti.get("pattern"), ti.get("glob")]
    for t in [x for x in targets if x]:
        if SECRET_RE.search(t):
            deny(f"{t}: credentials and keys are off limits.")
        r = rel(C, t) if tool == "Read" else None
        hit = LABEL_RE.search(t) or (r and C.match_any(r, C.config()["paths"]["label_bearing_globs"]))
        if hit and not milestone_open(C):
            deny(f"{t} holds outer-test labels/results. They are read only inside a milestone on a harvested FULL run "
                 "(`ledger.py milestone open --run RUN --reason ...`), which is counted as a test peek. Decisions use "
                 "inner out-of-fold metrics (.rca/runs/<id>/metrics.json).")


def tokens(cmd):
    try:
        return shlex.split(cmd, posix=True)
    except ValueError:
        return cmd.split()


def write_targets(cmd):
    """Paths a shell command may write or delete (approximate, conservative)."""
    out = []
    for m in re.finditer(r"(?:^|[^<>&\d])>{1,2}\s*([^\s;|&]+)", cmd):
        out.append(m.group(1))
    toks = tokens(cmd)
    for i, t in enumerate(toks):
        if t in ("tee", "truncate", "rm", "rmdir", "unlink", "shred") or t.startswith("chmod") or t == "chown":
            out += [x for x in toks[i + 1:] if not x.startswith("-") and x not in ("|", ";", "&&")][:20]
        if t in ("cp", "mv", "rsync", "ln", "install"):
            args = [x for x in toks[i + 1:] if not x.startswith("-")]
            if args:
                out += args[-1:] if t == "cp" else args
        if t in ("sed", "perl") and any(x.startswith("-i") or x.startswith("-pi") for x in toks[i + 1:i + 4]):
            out += [x for x in toks[i + 1:] if "/" in x or "." in x][-3:]
        if t in ("git",) and i + 1 < len(toks) and toks[i + 1] in ("checkout", "restore"):
            out += [x for x in toks[i + 2:] if not x.startswith("-")]
    if re.search(r"open\([^)]*['\"][wa]['\"]", cmd) or "write_text(" in cmd or "write_bytes(" in cmd:
        out += re.findall(r"['\"]([\w./-]+\.\w+)['\"]", cmd)
    return [t.strip("'\"") for t in out if t and t not in ("/dev/null", "&1", "&2")]


def check_bash(C, ti):
    cmd = ti.get("command", "")
    cfg = C.config()
    is_tool = bool(TOOLS_CALL.search(cmd)) and not re.search(r"[;&|]\s*(?!python3? tools/rca)", cmd.split("tools/rca", 1)[-1])
    if SECRET_RE.search(cmd) and re.search(r"\b(cat|less|head|tail|cp|scp|grep|base64)\b", cmd):
        deny("credentials and keys are off limits.")
    # environment invariants and cluster rules
    if re.search(r"\b(pip3?|conda|mamba|micromamba)\s+(install|uninstall|update|upgrade|remove|create|env\s+(update|remove|create))\b", cmd) \
            or re.search(r"\bconda\s+init\b|\bpython3?\s+-m\s+pip\s+(install|uninstall)\b", cmd):
        deny("The p14 environment (torch 2.14.1+cu126 and the pins in requirements-ruche.txt) is an invariant: every fit "
             "records it. Never install or change packages; ask the user (ledger.py ask add ...).")
    if re.search(r">>?\s*~?/?[^\s]*\.bashrc|\bnano\s+~?/?\.bashrc|conda\s+init", cmd):
        deny("Ruche forbids editing ~/.bashrc / conda init.")
    # compute on the login node / raw SLURM
    if not is_tool:
        for pat in cfg.get("login_node_blocked_patterns", []):
            if re.search(pat, cmd):
                deny(f"`{cmd[:120]}` computes on the login node or bypasses the RCA chain. Training, extraction, freeze, "
                     "scoring, diagnose and tests run inside jobs staged by `python3 tools/rca/stage.py` (harvest runs "
                     "diagnose/score/metrics). Read results from .rca/runs/<id>/.")
        if re.search(r"(^|[\s;&|(])sbatch\b", cmd):
            deny("Submit only through `python3 tools/rca/stage.py` (it snapshots the commit, links caches, chains "
                 "prepare/tests/train/harvest and records the run in the ledger).")
    m = re.search(r"\bscancel\b(.*)", cmd)
    if m:
        args = m.group(1)
        if re.search(r"(-u|--user|--name|-n|--partition|-p|--state|-t)\b", args):
            deny("scancel only specific job ids of your RCA runs (never by user/name/partition).")
        ids = set(re.findall(r"\b(\d+)(?:_\d+)?\b", args))
        mine = {str(j) for r in C.all_runs() for j in (r.get("jobs") or {}).values()}
        if not ids or not ids <= mine:
            deny(f"scancel {sorted(ids)}: only job ids recorded in .rca/runs/*/meta.json may be cancelled "
                 "(other jobs may be the user's, e.g. RUL-Fuse).")
    # git safety
    if re.search(r"\bgit\b", cmd):
        if re.search(r"\bgit\s+push\b", cmd) and "tools/rca/publish.py" not in cmd:
            deny("Pushing happens only through `python3 tools/rca/publish.py` after a change is fully validated "
                 "(accepted + review APPROVE + tests + integrity).")
        if re.search(r"\bgit\s+(reset\s+--hard|clean\b|rebase\b|filter-branch|filter-repo|push\s+.*(-f\b|--force))", cmd) \
                or re.search(r"\bgit\s+commit\b.*--amend", cmd) or re.search(r"\bgit\s+(checkout|restore)\s+(--\s+)?\.(\s|$)", cmd) \
                or re.search(r"\bgit\s+(branch\s+-D|update-ref\s+-d|reflog\s+expire|gc\s+--prune)", cmd) \
                or re.search(r"\bgit\s+stash\b(?!\s+list)", cmd):
            deny("History is evidence: no reset --hard, clean, rebase, amend, force-push, stash or bulk restore (stash would "
                 "hide ledger state). Undo a change "
                 "with `git revert --no-edit <sha>`; discard one uncommitted file with `git restore <file>`.")
        if re.search(r"co-authored-by:.*(claude|anthropic)|generated with .*claude", cmd, re.I):
            deny("Commits carry no AI attribution (repository owner's request). Remove the trailer.")
        if re.search(r"\bgit\s+commit\b.*--no-verify", cmd):
            deny("no --no-verify.")
    # label-bearing reads
    if LABEL_RE.search(cmd) and not milestone_open(C) and not is_tool:
        deny("This command touches outer-test labels/results (refit.json, test.json, recompute/studies/adaptation, "
             "diagnostics of full runs). Read them only inside a milestone (`ledger.py milestone open --run RUN`).")
    # deletions of run data / caches
    if re.search(r"\brm\b", cmd):
        danger = ["$WORKDIR", "${WORKDIR}", "/workdir/", "p14-rca", "hf_cache", "rul_data", "p14_data", ".conda",
                  "wp09-descriptors", "wp09-multimodal", "wp09-mantis", ".rca", ".git", "artifacts/wp01", "~"]
        if re.search(r"\brm\s+(-\w*[rRf]\w*\s+)+", cmd) and any(d in cmd for d in danger):
            deny("Run data, caches, environments and evidence are deleted only by `python3 tools/rca/prune.py --apply` "
                 "(keeps references and a manifest).")
    # writes to protected / ledger / label / guarded files through the shell
    if not is_tool:
        for t in write_targets(cmd):
            if in_runs_root(C, t):
                deny(f"{t}: run snapshots are immutable (and deleted only by prune.py).")
            r = rel(C, t) if os.path.isabs(t) else t.lstrip("./")
            if not r:
                continue
            kind = classify(C, r)
            if kind in ("protected", "ledger_managed", "label_bearing"):
                deny(f"shell write to {r} ({kind}) is not allowed. Use the ledger/tools or ask the user.")
            if kind == "append_only" and not re.search(r">>\s*" + re.escape(t), cmd):
                deny(f"{r} is append-only: use the Edit tool to insert a dated entry.")
            if kind == "guarded":
                it = C.current_iteration()
                if not it or it["status"] != "patching":
                    deny(f"shell write to pipeline file {r} outside an open 'patching' iteration (use ledger.py open first).")


def main():
    data = read_input()
    C = common()
    if C is None:
        return
    tool, ti = data.get("tool_name", ""), data.get("tool_input") or {}
    if tool in ("Edit", "Write", "NotebookEdit", "MultiEdit"):
        check_edit(C, tool, ti)
    elif tool in ("Read", "Grep", "Glob"):
        check_read(C, tool, ti)
    elif tool == "Bash":
        check_bash(C, ti)


if __name__ == "__main__":
    safe(main)
