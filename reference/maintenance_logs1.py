"""Reference generator for synthetic maintenance logs (VLT-HMM spec §46). Stdlib only.

A starting point for wp10: adapt the INPUT ADAPTER to the real Nonastreda event fields found in the Milestone 1 audit.
Never add a field that is not on ALLOWED_FIELDS (tests enforce it).

Input: one tool's chronological events (dicts with ALLOWED_FIELDS). Output: log entries
  {event, written_at_event, segments: [{tag, text}], generator}
Guarantees (tested in test_maintenance_logs.py): deterministic, prefix-invariant (entries for events <= e depend only
on events <= e), no tool identifier in text, every sentence tagged, no inspection outcome, no lifetime normalization.
"""

import hashlib
import math
import random

VERSION = "maintlog-ref-1"
ALLOWED_FIELDS = {"event", "kind", "tau_s", "photo", "force_present", "force_copied", "force_quality_flags",
                  "rms_axes"}           # rms_axes: per-axis RMS of the current pass (causal, from the 60-descriptor bank)
FORBIDDEN_FIELDS = {"y", "rul", "target", "endpoint", "dulled", "life_s", "final", "n_events", "tool_id", "fold",
                    "label", "outcome"}

CFG = dict(skip_p=0.25, late_p=0.15, late_max=3, force_omit_p=0.4, level_noise_p=0.2, maint_rate_per_min=0.12,
           thresholds=(0.05, 0.15), ref_ops=4, round_min=1.0)

P = {  # paraphrase banks (>= 6 each); no numbers about the tool's state except rounded exposure
    "process": ["approx. {m} min of cutting on this tool so far.", "Running total about {m} min cutting.",
                "~{m} min cut so far, pass {p}.", "Pass {p} done, about {m} min on the clock.",
                "Tool has roughly {m} min of cutting.", "cut time so far ~{m} min (pass {p})."],
    "since_insp": ["{k} passes since last insp.", "Last check was {k} passes ago.", "{k} passes since the tool was looked at.",
                   "Inspection {k} passes back.", "No check for {k} passes.", "{k} passes since previous inspection."],
    "inspection": ["Scheduled inspection, photo taken.", "Insp. done, picture stored.", "Routine check, image captured.",
                   "Tool inspected and photographed.", "Planned check: photo logged.", "Inspection round, photo ok to file."],
    "maint": ["Coolant topped up.", "Chips cleared from the work zone.", "Re-clamped the workpiece.",
              "Checked coolant concentration.", "Wiped the fixture.", "Spindle warm-up before next pass.",
              "Filter on coolant line changed.", "No maintenance action."],
    "data_drop": ["Force channel {a} dropped out during the pass.", "Signal {a} missing for part of the pass.",
                  "DAQ lost channel {a}.", "{a} recording incomplete.", "Gap in {a} data.", "Sensor {a} flaky this pass."],
    "data_copy": ["Recording looks repeated from previous pass.", "Force file seems duplicated.",
                  "Same recording as last pass, flagged.", "Possible copied force file.", "Duplicate recording noted.",
                  "Data file repeated, check later."],
    "force": {-2: ["Cut feels lighter than at start.", "Sounds smoother than the first passes.", "Less effort than early on.",
                   "Very quiet cut.", "Feed feels easy.", "Lighter load than usual."],
              -1: ["Cut slightly lighter than before.", "A bit smoother today.", "Load seems a little lower.",
                   "Sound slightly softer.", "Feed felt a touch easier.", "Marginally lighter cut."],
              0: ["Cut feels normal.", "Nothing unusual in the sound.", "Feed felt normal.", "Same as early passes.",
                  "Normal cutting noise.", "Load as expected."],
              1: ["Cut sounds a bit rougher.", "Slightly more effort than at start.", "A little chatter on exit.",
                  "Load seems up a bit.", "Sound slightly harsher.", "Feed a touch heavier."],
              2: ["Cut sounds clearly rougher than at start.", "Noticeably more effort.", "Chatter on exit, louder cut.",
                  "Heavy-sounding cut.", "Load clearly higher than early on.", "Harsh noise during the pass."]},
}
AXES = ("Fx", "Fy", "Fz")


def _rng(seed, tool_key, event):
    h = hashlib.sha256(f"{seed}|{tool_key}|{event}".encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def _pick(rng, bank):
    s = rng.choice(bank)
    if rng.random() < 0.05:              # occasional casing / typo noise
        s = s.lower()
    return s


def _check(ev):
    bad = set(ev) & FORBIDDEN_FIELDS
    if bad:
        raise ValueError(f"forbidden fields in generator input: {sorted(bad)}")
    extra = set(ev) - ALLOWED_FIELDS
    if extra:
        raise ValueError(f"fields not on the allowlist: {sorted(extra)} (audit them first)")


def _level(ratio, th):
    x = math.log(max(ratio, 1e-9))
    a, b = th
    return -2 if x < -b else -1 if x < -a else 0 if x <= a else 1 if x <= b else 2


def generate(events, tool_key, seed=0, cfg=None, variant="full"):
    """Entries for one tool. tool_key seeds randomness only and never appears in text.
    variant: full | noforce | null. (K-shuffled is produced downstream by permuting entries of training tools.)"""
    c = dict(CFG, **(cfg or {}))
    out, pending, ref, last_insp, maint_clock = [], [], [], None, 0.0
    for i, ev in enumerate(events):
        _check(ev)
        rng = _rng(seed, tool_key, ev["event"])
        if ev.get("rms_axes") and len(ref) < c["ref_ops"] and ev.get("force_present") and not ev.get("force_copied"):
            ref.append(ev["rms_axes"])                      # causal early-life reference (first ops, earlier only)
        segs = []
        if variant != "null":
            m = round(ev["tau_s"] / 60 / c["round_min"]) * c["round_min"]
            segs.append(dict(tag="process", text=_pick(rng, P["process"]).format(m=int(m), p=ev["event"] + 1)))
            if last_insp is not None and rng.random() < 0.5:
                segs.append(dict(tag="process", text=_pick(rng, P["since_insp"]).format(k=ev["event"] - last_insp)))
            if ev["kind"] == "inspection":
                segs.append(dict(tag="process", text=_pick(rng, P["inspection"])))
            dt_min = (ev["tau_s"] - (events[i - 1]["tau_s"] if i else 0.0)) / 60
            maint_clock += dt_min
            if rng.random() < 1 - math.exp(-c["maint_rate_per_min"] * max(dt_min, 0)):
                segs.append(dict(tag="maint", text=_pick(rng, P["maint"])))
            for ax in ev.get("force_quality_flags") or []:
                segs.append(dict(tag="data", text=_pick(rng, P["data_drop"]).format(a=ax)))
            if ev.get("force_copied"):
                segs.append(dict(tag="data", text=_pick(rng, P["data_copy"])))
            if (variant == "full" and ev.get("force_present") and not ev.get("force_copied") and ev.get("rms_axes")
                    and len(ref) >= 1 and rng.random() >= c["force_omit_p"]):
                med = [sorted(r[a] for r in ref)[len(ref) // 2] for a in range(len(ev["rms_axes"]))]
                ratio = sum(ev["rms_axes"]) / max(sum(med), 1e-9)
                lv = _level(ratio, c["thresholds"])
                if rng.random() < c["level_noise_p"]:
                    lv = max(-2, min(2, lv + rng.choice((-1, 1))))
                segs.append(dict(tag="force", text=_pick(rng, P["force"][lv])))
        if ev["kind"] == "inspection":
            last_insp = ev["event"]
        skip = ev["kind"] != "inspection" and rng.random() < c["skip_p"]
        if not skip:
            delay = rng.randint(1, c["late_max"]) if (ev["kind"] != "inspection" and rng.random() < c["late_p"]) else 0
            pending.append((ev["event"] + delay, dict(event=ev["event"], segments=segs)))
        # release entries whose write time has come (written_at_event = availability)
        for when, ent in sorted([p for p in pending if p[0] <= ev["event"]], key=lambda p: p[1]["event"]):
            out.append(dict(ent, written_at_event=ev["event"], generator=VERSION))
        pending = [p for p in pending if p[0] > ev["event"]]
    return out
