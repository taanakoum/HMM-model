"""SessionStart (startup, resume, clear, compact): re-inject the loop state so the agent never works from a stale
memory of the investigation. Cheap: no cluster calls."""

import time
from collections import Counter

from _lib import PROJECT, common, context, read_input, safe


def main():
    data = read_input()
    C = common()
    if C is None:
        return
    src = data.get("source", "startup")
    led = C.ledger()
    lines = [f"RCA LOOP CONTEXT ({src}). You are the Opus lead of the Project 14 HMM root-cause loop. "
             "Rules: CLAUDE.md. First action of every session and before every change: "
             "`python3 tools/rca/ledger.py brief` (the hooks enforce it)."]
    if not (PROJECT / "CODEMAP.md").exists():
        lines.append("CODEMAP.md is missing: build the code map first (`python3 tools/rca/codemap.py --write`, then "
                     "annotate notes/codemap_notes.md with the code-cartographer subagent).")
    if not led:
        lines.append("No ledger yet: run the bootstrap (/rca-bootstrap) before anything else.")
        context("SessionStart", "\n".join(lines))
    cur = C.current_iteration(led)
    lines.append(f"Loop: {led['loop']['status']} ({led['loop'].get('reason', '')}). Open iteration: "
                 + (f"{cur['id']} [{cur['status']}] {cur['title']}" if cur else "none"))
    lines.append(f"References: proxy {led['reference'].get('proxy')}, full {led['reference'].get('full')}; "
                 f"outer-test peeks {led['test_peeks']}.")
    act = C.active_runs()
    if act:
        lines.append("RUNS IN FLIGHT (monitor them before anything else; delegate polling to the run-monitor subagent):")
        lines += [f"  - {m.get('last_monitor') or m['run_id'] + ' ' + m['status']}" for m in act]
    qs = [q for q in led.get("questions", []) if q["status"] == "open"]
    if qs:
        lines.append("OPEN QUESTIONS FOR THE USER (ask with AskUserQuestion if the user is present):")
        lines += [f"  - {q['id']}{' BLOCKING' if q.get('blocking') else ''}: {q['question']}" for q in qs]
    pend = [it["id"] for it in led["iterations"] if (it.get("publish") or {}).get("status") == "pending"]
    if pend:
        lines.append(f"Accepted but NOT PUBLISHED: {pend}: run `python3 tools/rca/publish.py`.")
    nolesson = [h["id"] for h in led["hypotheses"] if h["status"] == "confirmed_root_cause" and not h.get("lesson_skill")]
    if nolesson:
        lines.append(f"Confirmed root causes without a lesson skill: {nolesson}: write one (skill-forge skill).")
    kinds = Counter()
    for m in C.all_runs():
        for k in {e.get("kind") for e in (m.get("errors") or [])}:
            kinds[k] += 1
    rec = [k for k, n in kinds.items() if n >= 2 and k]
    if rec:
        lines.append(f"Recurrent error kinds across runs: {rec}. If no lesson skill covers them, write one.")
    cal = C.load_json(C.rca_dir() / "calibration.json")
    lines.append("Proxy calibration: " + (f"{cal.get('status')} (MDE {cal.get('mde_s')} s, folds {cal.get('folds')}, seeds "
                                          f"{cal.get('seeds')})" if cal else "NOT DONE (do it right after the baseline)"))
    used = sum((m.get("gpu_hours") or m.get("est_gpu_hours") or 0) for m in C.all_runs()
               if m.get("submitted_epoch", 0) > time.time() - 86400)
    lines.append(f"GPU-hours in the last 24 h: {used:.2f} / {C.config()['budget']['gpu_hours_per_day']}.")
    lines.append("Model split: you (Opus) reason, plan, diagnose errors, decide. Delegate polling (run-monitor), ledger "
                 "bookkeeping (ledger-scribe), staging (run-stager), code search (code-cartographer) and literature "
                 "search (paper-scout) to the Sonnet subagents; the rca-reviewer (Opus) audits every acceptance.")
    context("SessionStart", "\n".join(lines))


if __name__ == "__main__":
    safe(main)
