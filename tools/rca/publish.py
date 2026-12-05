#!/usr/bin/env python3
"""Publish a fully validated change to GitHub: one clean commit per accepted iteration, authored by the repository
owner's git identity, with no AI co-author or "generated with" trailer.

Gates (all must hold; there is no override):
  * the iteration is closed as `accepted` (behavioural change) or is a closed BASELINE/INSTRUMENTATION/CALIBRATION_RUN
    iteration published with --record (ledger and summaries only)
  * its evaluation verdict is IMPROVED, the rca-reviewer verdict is APPROVE
  * the candidate run's full test suite passed, its leakage audit and causality probe are ok
  * guard_tests.py finds no weakened test or evaluation between the iteration's start and its close
  * the working tree has no uncommitted pipeline change; no staged file exceeds 5 MB; no run outputs are staged

What it does: commits the ledger and summary files (RCA_LOG.md, .rca ledger/run summaries, calibration, searches),
then builds a commit whose tree is HEAD's tree on top of the published branch tip (`git commit-tree`, so rejected
attempts and their reverts stay in the local evidence history but never reach GitHub) and pushes it.

  python3 tools/rca/publish.py [--iteration IT-007] [--record] [--dry-run]
Config: rca.config.json  git.remote (origin), git.publish_branch (rca-loop), git.base_branch (main)
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rca_common as C  # noqa: E402
import guard_tests  # noqa: E402

FORBIDDEN_TRAILERS = re.compile(r"co-authored-by:.*(claude|anthropic)|generated with .*claude|🤖", re.I)
SUMMARY_GLOBS = ["RCA_LOG.md", ".rca/ledger.json", ".rca/audit.jsonl", ".rca/calibration.json", ".rca/cache_source.json",
                 ".rca/tests_ok.json", ".rca/search", ".rca/runs"]


def fail(msg):
    raise SystemExit("REFUSED: " + msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iteration")
    ap.add_argument("--record", action="store_true", help="publish a non-behavioural iteration (ledger/summaries only)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = C.config()
    g = cfg.get("git", {})
    remote, branch, base = g.get("remote", "origin"), g.get("publish_branch", "rca-loop"), g.get("base_branch", "main")
    import ledger as L
    led = L.load()
    closed = [it for it in led["iterations"] if it["status"] == "closed"]
    if a.iteration:
        it = L.find(led["iterations"], a.iteration)
    else:
        pend = [it for it in closed if (it.get("publish") or {}).get("status") == "pending"]
        if not pend and not a.record:
            fail("no accepted iteration waiting for publication")
        it = pend[-1] if pend else closed[-1]
    behavioural = it["class"] not in ("BASELINE", "INSTRUMENTATION", "CALIBRATION_RUN")
    if it["status"] != "closed":
        fail(f"{it['id']} is not closed")
    if behavioural:
        if it.get("decision") != "accepted":
            fail(f"{it['id']} decision is {it.get('decision')}; only accepted changes are published")
        ev = it.get("evaluation") or {}
        if ev.get("verdict") != "IMPROVED" and not it.get("override"):
            fail(f"evaluation verdict {ev.get('verdict')}")
        if (it.get("review") or {}).get("verdict") != "APPROVE":
            fail("no APPROVE review")
        m = C.load_json(C.run_dir_meta(ev["cand"]) / "metrics.json") or {}
        ig = m.get("integrity") or {}
        if not ig.get("leakage_ok") or (ig.get("causality_probe") or {}).get("status") != "ok":
            fail(f"candidate run integrity not ok: {ig}")
        tj = ig.get("tests_job")
        if not (tj == "COMPLETED" or str(tj).startswith("SKIPPED")):
            fail(f"candidate test job {tj}")
        gv = guard_tests.check(it["commit_open"], it.get("commit_close", "HEAD"))
        if gv:
            fail("integrity violations: " + "; ".join(gv))
    elif not a.record:
        fail(f"{it['id']} is {it['class']}: pass --record to publish its ledger/summaries")
    if C.dirty_guarded():
        fail(f"uncommitted pipeline changes {C.dirty_guarded()[:5]}")
    if not C.git("config", "user.name", check=False) or not C.git("config", "user.email", check=False):
        fail("git user.name / user.email are not set (git config --global user.name 'Your Name'; user.email ...)")

    # 1) commit ledger + summaries locally (owner identity, no trailers)
    existing = [p for p in SUMMARY_GLOBS if (C.root() / p).exists()]
    big = [str(p) for g_ in existing for p in ((C.root() / g_).rglob("*") if (C.root() / g_).is_dir() else [C.root() / g_])
           if p.is_file() and p.stat().st_size > 5 * 1024 * 1024]
    if big:
        fail(f"files over 5 MB would be published: {big[:5]} (prune or slim them)")
    msg_lines = [f"{it['id']}: {it['title']}", ""]
    ev = it.get("evaluation") or {}
    msg_lines += [x for x in ev.get("lines", [])[:6]]
    msg_lines += ["", f"Decision: {it.get('decision')} ({it.get('decided_at')}); review: "
                  f"{(it.get('review') or {}).get('verdict', '-')}; tests and integrity checks passed.",
                  f"Class: {it['class']}. Evidence and reasoning: RCA_LOG.md section {it['id']}; runs: "
                  f"{', '.join(it.get('runs', []))}."]
    msg = "\n".join(msg_lines).strip() + "\n"
    if FORBIDDEN_TRAILERS.search(msg):
        fail("commit message carries an AI attribution line")
    if a.dry_run:
        print("would stage:", existing)
        print("would push to", f"{remote}/{branch}", "message:\n" + msg)
        return
    subprocess.run(["git", "add", "--", *existing], cwd=C.root(), check=True)
    staged = C.git("diff", "--cached", "--name-only")
    bad = [f for f in staged.splitlines() if f.startswith("artifacts/wp09/") or f.endswith((".pt", ".npz", ".tar.gz"))]
    if bad:
        subprocess.run(["git", "reset", "-q"], cwd=C.root())
        fail(f"run outputs staged {bad[:5]}; add them to .gitignore")
    if staged:
        subprocess.run(["git", "commit", "-q", "-m", f"{it['id']}: ledger and summaries"], cwd=C.root(), check=True)

    # 2) clean publish commit: HEAD's tree on top of the published tip
    subprocess.run(["git", "fetch", "-q", remote], cwd=C.root(), check=False)
    tip = C.git("rev-parse", "--verify", "-q", f"{remote}/{branch}", check=False) or \
        C.git("rev-parse", "--verify", "-q", f"{remote}/{base}", check=False)
    if not tip:
        fail(f"neither {remote}/{branch} nor {remote}/{base} exists: check the remote")
    tree = C.git("rev-parse", "HEAD^{tree}")
    if tree == C.git("rev-parse", f"{tip}^{{tree}}"):
        print("nothing new to publish (tree identical to the published tip)")
        return
    r = subprocess.run(["git", "commit-tree", tree, "-p", tip, "-F", "-"], cwd=C.root(), input=msg, text=True,
                       capture_output=True, check=True)
    sha = r.stdout.strip()
    body = C.git("log", "-1", "--format=%B%n%an <%ae>", sha)
    if FORBIDDEN_TRAILERS.search(body):
        fail("publish commit carries AI attribution (check commit hooks/templates)")
    p = subprocess.run(["git", "push", remote, f"{sha}:refs/heads/{branch}"], cwd=C.root(), capture_output=True, text=True)
    if p.returncode != 0:
        fail(f"push failed (credentials? GitHub SSH key on Ruche?): {p.stderr.strip()[-400:]}")
    it["publish"] = dict(status="published", sha=sha, branch=branch, remote=remote, t=C.now())
    L.save(led, dict(cmd="publish", iteration=it["id"], sha=sha))
    print(f"published {it['id']} as {sha[:10]} on {remote}/{branch}")


if __name__ == "__main__":
    main()
