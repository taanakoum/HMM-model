"""Stop gate: the agent may not go idle while the loop has unfinished obligations
(runs in flight, unrecorded results, unvalidated edits, unpublished accepted changes, missing lessons).
It may stop when the loop is paused/escalated/resolved/out of budget, or after 8 consecutive blocks."""

import json

from _lib import block_stop, common, read_input, safe

MAX_BLOCKS = 8


def reasons(C, led):
    out = []
    act = C.active_runs()
    if act:
        out.append("Runs are still in flight: " + "; ".join(m.get("last_monitor") or m["run_id"] for m in act)
                   + ". Keep monitoring: `python3 tools/rca/monitor.py --watch` (Bash timeout 600000) or the run-monitor "
                   "subagent; on exit code 4 diagnose the error yourself first.")
    cur = C.current_iteration(led)
    if cur:
        dirty = C.dirty_guarded()
        if cur["status"] == "patching" and (dirty or C.runtime().get("edits", {}).get(cur["id"])) and not cur["runs"]:
            out.append(f"{cur['id']} has code edits ({dirty[:5] or 'committed'}) but no run: commit and stage a smoke/proxy "
                       "run, or restore the files and close the iteration as reverted with your reasoning.")
        harvested = [r for r in cur["runs"] if (C.run_meta(r) or {}).get("status") in ("harvested", "failed")]
        if harvested and not act and not cur.get("evaluation") and cur["class"] not in ("BASELINE", "CALIBRATION_RUN"):
            out.append(f"{cur['id']}: runs {harvested} finished. Read their metrics, run `ledger.py evaluate --cand <run>`, "
                       "get the rca-reviewer verdict and close with reasoning and proof.")
        if cur.get("evaluation") and not act:
            out.append(f"{cur['id']} is evaluated ({cur['evaluation'].get('verdict')}) but not closed: review, decide, close.")
        if cur["class"] in ("BASELINE", "CALIBRATION_RUN") and harvested and not act:
            out.append(f"{cur['id']} ({cur['class']}) runs finished: extract and record the results, then close it.")
    pend = [it["id"] for it in led["iterations"] if (it.get("publish") or {}).get("status") == "pending"]
    if pend:
        out.append(f"Accepted change(s) {pend} are not published: `python3 tools/rca/publish.py`.")
    nolesson = [h["id"] for h in led["hypotheses"] if h["status"] == "confirmed_root_cause" and not h.get("lesson_skill")]
    if nolesson:
        out.append(f"Confirmed root cause(s) {nolesson} have no lesson skill: write .claude/skills/lesson-<slug>/SKILL.md "
                   "(skill-forge) and link it (`ledger.py hypo set --id H-x --lesson-skill <path>`).")
    if not cur and not act and not out:
        closed = [it for it in led["iterations"] if it["status"] == "closed"]
        streak = 0
        for it in reversed(closed):
            if it.get("decision") == "accepted":
                break
            streak += 1
        lim = C.config()["budget"]["max_iterations_without_progress"]
        if streak >= lim:
            out.append(f"{streak} iterations without an accepted change (limit {lim}). Step back: rebuild the root-cause "
                       "board from all evidence, consider DATA_LIMITED and literature ideas (paper-scout), and ask the "
                       "user about direction (`ledger.py ask add ... --blocking`, then `ledger.py halt --reason escalated`).")
        else:
            out.append("The loop is running and nothing is open. Continue: `ledger.py brief`, update the root-cause board, "
                       "pick the highest-value discriminating experiment or backlog item, `ledger.py open ...`.")
    return out


def main():
    data = read_input()
    C = common()
    if C is None:
        return
    led = C.ledger()
    if not led:
        return
    rt = C.runtime()
    if data.get("stop_hook_active") and rt.get("stop_blocks", 0) >= MAX_BLOCKS:
        rt["stop_blocks"] = 0
        C.save_runtime(rt)
        return
    status = led["loop"]["status"]
    if status != "running":
        if status == "escalated" and not any(q["status"] == "open" for q in led.get("questions", [])):
            block_stop("Loop escalated but no open question is recorded: `ledger.py ask add --question ... --blocking`.")
        rt["stop_blocks"] = 0
        C.save_runtime(rt)
        return
    rs = reasons(C, led)
    if not rs:
        rt["stop_blocks"] = 0
        C.save_runtime(rt)
        return
    rt["stop_blocks"] = rt.get("stop_blocks", 0) + 1
    C.save_runtime(rt)
    if rt["stop_blocks"] > MAX_BLOCKS:
        rt["stop_blocks"] = 0
        C.save_runtime(rt)
        return
    block_stop("RCA loop not finished (" + str(rt["stop_blocks"]) + f"/{MAX_BLOCKS}):\n- " + "\n- ".join(rs)
               + "\nIf you genuinely need the user, record the question (ledger.py ask add) and halt "
                 "(ledger.py halt --reason escalated|paused --text ...).")


if __name__ == "__main__":
    safe(main)
