"""Synthetic maintenance-log generator (VLT-HMM spec §46), adapted from reference/maintenance_logs.py to the audited
Nonastreda event stream (docs/vlt-hmm/AUDIT.md). Stdlib only; fits nothing; fold-independent.

Input: one tool's chronological events, dicts restricted to ALLOWED_FIELDS:
  event        chronological index in the tool's input stream (pass ends and inspections)
  event_id     release event id of the tool's own stream (never written into text; carried to the output)
  kind         "pass_end" | "inspection"
  tau_s        cumulative cutting exposure (s) of the event
  operation    pass counter of the release (counts estimated passes of missing runs)
  force_present  the pass has a usable, non-copied force recording
  force_copied   the pass had a recording that was copied/quarantined (no force reaches the model)
  rms_axes     per-axis RMS of the pass's causal 8.192 s window (from the 60-descriptor bank), or None

Output entries: {event, event_id, written_at_event, written_at_event_id, segments: [{tag, text}], generator}.

Guarantees (tests/unit/test_maintenance_logs.py): deterministic; prefix-invariant (entries written at events <= e
depend only on events <= e); no tool identifier in text; every sentence tagged; inspection entries carry the same
segment types whatever the tool's state; exposure stated only in rounded absolute minutes, never relative to the
lifetime. The early-life force reference is the median of earlier readings at operation <= 4, the current event
excluded (as wp02.features.replay).

Deviation from the reference generator: the reference appended the current reading to the early-life reference
before using it; here the current event never enters its own reference, matching wp02 and §46.2.
"""
import hashlib
import math
import random

VERSION = "maintlog-1"
ALLOWED_FIELDS = {"event", "event_id", "kind", "tau_s", "operation", "force_present", "force_copied", "rms_axes"}
FORBIDDEN_FIELDS = {"y", "rul", "rul_s", "rul_valid", "target", "endpoint", "endpoint_s", "dulled", "label",
                    "image_label", "life_s", "final", "n_events", "tool", "tool_id", "fold", "outcome", "gaps",
                    "flank_wear", "overhang"}
VARIANTS = ("full", "noforce", "null")
TAGS = ("process", "maint", "data", "force")

CFG = dict(skip_p=0.25, late_p=0.15, late_max=3, force_omit_p=0.4, level_noise_p=0.2, maint_rate_per_min=0.12,
           thresholds=(0.05, 0.15), ref_ops=4, round_min=1.0)

P = {  # paraphrase banks (>= 6 each); no number about the tool's state except rounded exposure and pass count
    "process": ["approx. {m} min of cutting on this tool so far.", "Running total about {m} min cutting.",
                "~{m} min cut so far, pass {p}.", "Pass {p} done, about {m} min on the clock.",
                "Tool has roughly {m} min of cutting.", "cut time so far ~{m} min (pass {p})."],
    "since_insp": ["{k} passes since last insp.", "Last check was {k} passes ago.",
                   "{k} passes since the tool was looked at.", "Inspection {k} passes back.", "No check for {k} passes.",
                   "{k} passes since previous inspection."],
    "inspection": ["Scheduled inspection, photo taken.", "Insp. done, picture stored.", "Routine check, image captured.",
                   "Tool inspected and photographed.", "Planned check: photo logged.",
                   "Inspection round, photo ok to file."],
    "maint": ["Coolant topped up.", "Chips cleared from the work zone.", "Re-clamped the workpiece.",
              "Checked coolant concentration.", "Wiped the fixture.", "Spindle warm-up before next pass.",
              "Filter on coolant line changed.", "No maintenance action."],
    "data_copy": ["Recording looks repeated from previous pass.", "Force file seems duplicated.",
                  "Same recording as last pass, flagged.", "Possible copied force file.", "Duplicate recording noted.",
                  "Data file repeated, check later."],
    "force": {-2: ["Cut feels lighter than at start.", "Sounds smoother than the first passes.",
                   "Less effort than early on.", "Very quiet cut.", "Feed feels easy.", "Lighter load than usual."],
              -1: ["Cut slightly lighter than before.", "A bit smoother today.", "Load seems a little lower.",
                   "Sound slightly softer.", "Feed felt a touch easier.", "Marginally lighter cut."],
              0: ["Cut feels normal.", "Nothing unusual in the sound.", "Feed felt normal.", "Same as early passes.",
                  "Normal cutting noise.", "Load as expected."],
              1: ["Cut sounds a bit rougher.", "Slightly more effort than at start.", "A little chatter on exit.",
                  "Load seems up a bit.", "Sound slightly harsher.", "Feed a touch heavier."],
              2: ["Cut sounds clearly rougher than at start.", "Noticeably more effort.",
                  "Chatter on exit, louder cut.", "Heavy-sounding cut.", "Load clearly higher than early on.",
                  "Harsh noise during the pass."]},
}


def config_hash(cfg=None):
    c = dict(CFG, **(cfg or {}))
    return hashlib.sha256(repr((VERSION, sorted(c.items()), sorted((k, repr(v)) for k, v in P.items()))).encode()
                          ).hexdigest()[:16]


def _rng(seed, tool_key, event):
    h = hashlib.sha256(f"{seed}|{tool_key}|{event}".encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def _pick(rng, bank):
    s = rng.choice(bank)
    if rng.random() < 0.05:  # occasional casing noise
        s = s.lower()
    return s


def _check(ev):
    bad = set(ev) & FORBIDDEN_FIELDS
    if bad:
        raise ValueError(f"forbidden fields in generator input: {sorted(bad)}")
    extra = set(ev) - ALLOWED_FIELDS
    if extra:
        raise ValueError(f"fields not on the allowlist: {sorted(extra)} (audit them first)")


def _level(log_ratio, th):
    a, b = th
    x = log_ratio
    return -2 if x < -b else -1 if x < -a else 0 if x <= a else 1 if x <= b else 2


def _median(values):
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def force_level(rms, ref):
    """Coarse level of the current per-axis RMS against the early-life reference (list of earlier RMS triples):
    the mean over valid axes of log(rms / median reference), quantized with fixed thresholds. None if no valid axis."""
    logs = []
    for a, x in enumerate(rms):
        r = [v[a] for v in ref if v[a] is not None and v[a] > 0]
        if x is not None and x > 0 and r:
            logs.append(math.log(x / _median(r)))
    return _level(sum(logs) / len(logs), CFG["thresholds"]) if logs else None


def generate(events, tool_key, seed=0, cfg=None, variant="full"):
    """Entries for one tool. tool_key seeds randomness only and never appears in text.
    variant: full | noforce | null. K-shuffled is produced downstream by permuting training-tool entries."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    c = dict(CFG, **(cfg or {}))
    out, pending, ref, last_insp_pass, passes = [], [], [], None, 0
    for i, ev in enumerate(events):
        _check(ev)
        if i and ev["tau_s"] < events[i - 1]["tau_s"]:
            raise ValueError("events must be chronological")
        rng = _rng(seed, tool_key, ev["event"])  # identical draws in every variant: variants differ only in content
        is_pass = ev["kind"] == "pass_end"
        passes += is_pass
        segs = []
        m = int(round(ev["tau_s"] / 60 / c["round_min"]) * c["round_min"])
        segs.append(dict(tag="process", text=_pick(rng, P["process"]).format(m=m, p=passes)))
        if last_insp_pass is not None and rng.random() < 0.5:
            segs.append(dict(tag="process", text=_pick(rng, P["since_insp"]).format(k=passes - last_insp_pass)))
        if not is_pass:
            segs.append(dict(tag="process", text=_pick(rng, P["inspection"])))
        dt_min = (ev["tau_s"] - (events[i - 1]["tau_s"] if i else 0.0)) / 60
        if rng.random() < 1 - math.exp(-c["maint_rate_per_min"] * max(dt_min, 0.0)):
            segs.append(dict(tag="maint", text=_pick(rng, P["maint"])))
        if is_pass and ev.get("force_copied"):
            segs.append(dict(tag="data", text=_pick(rng, P["data_copy"])))
        rms = ev.get("rms_axes") if is_pass and ev.get("force_present") else None
        level = force_level(rms, ref) if rms else None
        omit = rng.random() < c["force_omit_p"]
        noise = rng.random() < c["level_noise_p"]
        shift = rng.choice((-1, 1))
        if level is not None and not omit:
            if noise:
                level = max(-2, min(2, level + shift))
            segs.append(dict(tag="force", text=_pick(rng, P["force"][level])))
        if rms and ev.get("operation", c["ref_ops"] + 1) <= c["ref_ops"]:
            ref.append(list(rms))  # appended after use: the current event is never in its own reference
        if not is_pass:
            last_insp_pass = passes
        skip = is_pass and rng.random() < c["skip_p"]
        late = is_pass and rng.random() < c["late_p"]
        delay = rng.randint(1, c["late_max"]) if late else 0
        if variant == "noforce":
            segs = [s for s in segs if s["tag"] != "force"]
        elif variant == "null":
            segs = []
        if not skip:
            pending.append((i + delay, dict(event=ev["event"], event_id=ev.get("event_id"), segments=segs)))
        for _, ent in sorted([p for p in pending if p[0] <= i], key=lambda p: p[1]["event"]):
            out.append(dict(ent, written_at_event=ev["event"], written_at_event_id=ev.get("event_id"),
                            generator=VERSION))
        pending = [p for p in pending if p[0] > i]
    return out


def text(entry, drop=()):
    """Whole-entry text with segments of the given tags withdrawn (replay: force/visual hidden)."""
    return " ".join(s["text"] for s in entry["segments"] if s["tag"] not in drop)
