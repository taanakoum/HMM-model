"""PostToolUse: record which pipeline files an iteration touched, warn at once when a test edit weakens tests,
and count a full Read of RCA_LOG.md as reading the ledger."""

from pathlib import Path

from _lib import PROJECT, common, context, read_input, safe


def main():
    data = read_input()
    C = common()
    if C is None:
        return
    tool, ti = data.get("tool_name", ""), data.get("tool_input") or {}
    if tool == "Read":
        p = ti.get("file_path", "")
        if p.endswith("RCA_LOG.md") and not ti.get("offset") and not ti.get("limit"):
            rt = C.runtime()
            rt["brief_sha"], rt["brief_at"] = C.ledger_sha(), C.now()
            C.save_runtime(rt)
        return
    if tool not in ("Edit", "Write", "NotebookEdit", "MultiEdit"):
        return
    p = ti.get("file_path") or ti.get("notebook_path") or ""
    try:
        r = str(Path(p).resolve().relative_to(PROJECT.resolve())).replace("\\", "/")
    except (ValueError, OSError):
        return
    it = C.current_iteration()
    if not it:
        return
    paths = C.config()["paths"]
    if C.match_any(r, paths["guarded_globs"]):
        rt = C.runtime()
        lst = rt.setdefault("edits", {}).setdefault(it["id"], [])
        if r not in lst:
            lst.append(r)
        C.save_runtime(rt)
    msgs = []
    if r.startswith("tests/") or r in ("configs/wp09.json", "configs/outages.yaml", "wp05/pilot.py"):
        import guard_tests
        v = guard_tests.check(it["commit_open"], "WORKTREE")
        if v:
            msgs.append("INTEGRITY WARNING: this edit weakens tests or the evaluation and will make the iteration "
                        "INVALID (no override):\n  " + "\n  ".join(v[:10]) + "\nRevert it now. Adding tests and "
                        "assertions is always allowed; removing, skipping or loosening them is not.")
    if C.match_any(r, paths["sensitive_globs"]):
        msgs.append(f"{r} is sensitive: closing as accepted will require --sensitive-justification and the reviewer "
                    "will audit this diff line by line.")
    if msgs:
        context("PostToolUse", "\n".join(msgs))


if __name__ == "__main__":
    safe(main)
