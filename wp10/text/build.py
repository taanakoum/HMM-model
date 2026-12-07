"""Build the synthetic maintenance logs for Nonastreda (VLT-HMM spec §46.4) from label-free inputs only:
the release event stream (inputs.json) and the WP09 descriptor cache (causal per-axis log RMS of each pass).
Never reads release targets, CSV labels, folds, or scoring code (tests/unit/test_maintenance_logs.py checks the
import graph and the file names this module reads).

  python -B -m wp10.text.build    writes artifacts/wp10-logs/nonastreda/<variant>/<tool>.jsonl, meta.json, sample.md
                                  (also called from wp09.diagnose)
"""
import json
import math
from pathlib import Path

import numpy as np

from . import logs

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/wp10-logs"
DS = "nonastreda"
SEED = 0
SAMPLE = 50


def stream_events(events, rms_by_id):
    """Release events of one tool (chronological) -> generator events restricted to logs.ALLOWED_FIELDS."""
    out = []
    for i, e in enumerate(events):
        is_pass = e["kind"] == "pass_end"
        rms = rms_by_id.get(e["event_id"]) if is_pass else None
        present = bool(is_pass and e.get("source_id") and rms is not None)
        out.append(dict(event=i, event_id=e["event_id"], kind=e["kind"], tau_s=float(e["tau_s"]),
                        operation=int(e["operation"]), force_present=present,
                        force_copied=bool(is_pass and not e.get("source_id")),
                        rms_axes=rms if present else None))
    return out


def rms_from_log(log_rms):
    """Descriptor column 1 is log(rms + 1e-6) per axis (wp02.features.physical_features); NaN -> None."""
    return [max(0.0, math.exp(float(x)) - 1e-6) if np.isfinite(x) else None for x in log_rms]


def read_inputs():
    from wp02.data import CLOCK, Release
    events = Release().read(f"{DS}/{CLOCK[DS]}/inputs.json")
    events = events if isinstance(events, list) else events.get("events", [])
    by_tool = {}
    for e in events:
        by_tool.setdefault(e["tool"], []).append(e)
    for u in by_tool:
        by_tool[u].sort(key=lambda e: (e["tau_s"], e["kind"] != "pass_end"))  # pass end before its photo
    return by_tool


def read_rms(tools):
    from wp02.data import load_series
    from wp09 import paths
    series = load_series(paths.descriptor_cache() / DS, tools)
    return {u: {str(i): rms_from_log(a[:, 1]) for i, a, h in zip(s.ids, s.absolute, s.force_hash) if h != ""}
            for u, s in series.items()}


def build(by_tool, rms, out=OUT):
    folder = out / DS
    meta = dict(generator=logs.VERSION, config_hash=logs.config_hash(), seed=SEED, dataset=DS, tools={})
    sample = []
    for u in sorted(by_tool):
        ev = stream_events(by_tool[u], rms.get(u, {}))
        for variant in logs.VARIANTS:
            entries = logs.generate(ev, u, SEED, variant=variant)
            tau = {e["event_id"]: e["tau_s"] for e in ev}
            path = folder / variant / f"{u}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w") as f:
                for ent in entries:
                    rec = dict(ent, availability_tau_s=tau[ent["written_at_event_id"]], variant=variant,
                               config_hash=meta["config_hash"])
                    f.write(json.dumps(rec) + "\n")
            if variant == "full":
                passes = sum(e["kind"] == "pass_end" for e in ev)
                insp = len(ev) - passes
                meta["tools"][u] = dict(events=len(ev), pass_ends=passes, inspections=insp, entries=len(entries),
                                        inspection_entries=sum(by_tool[u][x["event"]]["kind"] == "inspection"
                                                               for x in entries),
                                        late_entries=sum(x["written_at_event"] > x["event"] for x in entries),
                                        force_sentences=sum(s["tag"] == "force" for x in entries
                                                            for s in x["segments"]))
                sample += [(u, x) for x in entries]
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    picks = [sample[i] for i in np.linspace(0, len(sample) - 1, min(SAMPLE, len(sample))).astype(int)] if sample else []
    lines = [f"# Synthetic maintenance logs (simulated), {DS}, K-full, {logs.VERSION} {meta['config_hash']}", "",
             "Tool names are shown here for review only; they never appear in the text.", ""]
    for u, x in picks:
        lines.append(f"- {u} event {x['event']} (written at {x['written_at_event']}): " +
                     " ".join(f"[{s['tag']}] {s['text']}" for s in x["segments"]))
    (folder / "sample.md").write_text("\n".join(lines) + "\n")
    return meta


def main():
    from wp09 import paths
    paths.use_all_tool_caches()
    by_tool = read_inputs()
    meta = build(by_tool, read_rms(sorted(by_tool)))
    n = sum(t["entries"] for t in meta["tools"].values())
    print(f"wp10 logs: {len(meta['tools'])} tools, {n} K-full entries -> {OUT / DS}")


if __name__ == "__main__":
    main()
