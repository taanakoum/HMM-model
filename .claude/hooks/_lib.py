"""Shared helpers for the RCA hooks. Fail open on internal errors (a broken hook must not wedge the session),
deny on purpose with exit code 2 and a reason on stderr (Claude Code shows it to Claude)."""

import json
import os
import sys
from pathlib import Path

PROJECT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(PROJECT / "tools" / "rca"))
os.environ.setdefault("CLAUDE_PROJECT_DIR", str(PROJECT))


def read_input():
    try:
        return json.load(sys.stdin)
    except Exception:  # noqa: BLE001
        return {}


def deny(msg):
    sys.stderr.write("RCA GUARD: " + msg.strip() + "\n")
    sys.exit(2)


def context(event, text):
    print(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": text[:9500]}}))
    sys.exit(0)


def block_stop(reason):
    print(json.dumps({"decision": "block", "reason": reason[:4000]}))
    sys.exit(0)


def safe(main):
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"rca hook internal error (ignored): {type(e).__name__}: {e}\n")
        sys.exit(0)


def common():
    import rca_common as C
    if not (PROJECT / "rca.config.json").exists():
        return None
    C.ROOT = PROJECT
    return C


def milestone_open(C):
    led = C.ledger() or {}
    return any(not m.get("closed") for m in led.get("milestones", []))
