"""Apply the user's VLT decisions Q-009 (invariant §47.9), Q-010 (guard wp10/**) and Q-011 (GPU budget 24/day,
3/proxy) to rca.config.json. rca.config.json is protected from the agent, so the USER runs this:

    ! python3 notes/vlt_apply_user_decisions.py

Idempotent; prints the diff of what it changed. The stage.py wp10 mode (rest of Q-010) is prepared in Milestone 2,
when wp10.train exists, as a separate user-applied patch (tools/rca is protected too).
"""
import json
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "rca.config.json"
cfg = json.loads(path.read_text())
before = json.dumps(cfg, indent=1)
OLD = "Frozen encoders Mantis-8M / DINOv2-small / Qwen3-Embedding-0.6B"
NEW = ("Pinned frozen encoders (Mantis-8M, DINOv2-small, Qwen3-Embedding-0.6B at the revisions in configs/encoders.json) "
       "are the default and the baseline. New temporal encoders (PatchTST, PatchTST-MoE) may be trained per fit on fit "
       "tools only. Selective last-block fine-tuning and LoRA (r = 4) are allowed only as Milestone 8 ablations, one "
       "encoder at a time, never in a configuration selected before M8. (VLT spec §47.9, user decision Q-009, "
       "2026-12-06.)")
inv = cfg["project"]["invariants"]
hits = [i for i, s in enumerate(inv) if s.startswith(OLD)]
if hits:
    inv[hits[0]] = NEW
elif NEW not in inv:
    raise SystemExit("frozen-encoder invariant not found; edit by hand")
cfg["budget"]["gpu_hours_per_day"] = 24.0
cfg["budget"]["gpu_hours_per_proxy"] = 3.0
globs = cfg["paths"]["guarded_globs"]
if "wp10/**" not in globs:
    globs.insert(globs.index("wp09/**") + 1, "wp10/**")
after = json.dumps(cfg, indent=1)
if after == before:
    print("already applied")
else:
    path.write_text(after + "\n")
    import difflib
    print("".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True), "before", "after", n=0)))
