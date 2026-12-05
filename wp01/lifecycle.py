"""Pass-end input chronology and separately routed retrospective supervision."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from statistics import median

import numpy as np


@dataclass(frozen=True)
class Event:
    dataset: str
    tool: str
    event_id: str
    kind: str
    operation: int
    tau_s: float
    dt_s: float
    source_id: str | None
    source_hash: str | None
    capture_ns: int | None
    availability_ns: int | None
    availability_basis: str
    clock_version: str

    def __post_init__(self):
        if (
            not self.tool
            or not self.event_id
            or self.kind not in {"pass_end", "inspection"}
        ):
            raise ValueError("Invalid event identity")
        if not 0 <= self.dt_s <= self.tau_s or not np.isfinite(self.tau_s):
            raise ValueError("Invalid cutting exposure in seconds")
        if (self.source_id is None) != (self.source_hash is None):
            raise ValueError("Incomplete evidence identity")
        if self.capture_ns is not None and (
            self.availability_ns is None or self.availability_ns < self.capture_ns
        ):
            raise ValueError("Availability precedes capture")


@dataclass(frozen=True)
class ForecastTarget:
    event_id: str
    target_kind: str
    endpoint_rule: str
    clock_version: str
    rul_s: float | None
    rul_valid: bool

    def __post_init__(self):
        if self.rul_s is not None and (not np.isfinite(self.rul_s) or self.rul_s < 0):
            raise ValueError("Invalid remaining exposure")
        if self.rul_valid and (self.rul_s is None or self.rul_s <= 0):
            raise ValueError("Forecast loss requires a positive observed target")


def assemble(dataset, tool, events, endpoint_ns, stop_id, kind, rule, clock):
    """Convert integer exposure to public seconds once. Close outside positive forecast losses."""
    inputs, targets, seen = [], [], set()
    prior = 0
    for event_id, typ, op, tau, source, digest, capture, available, basis in events:
        if (
            event_id in seen
            or tau < prior
            or (endpoint_ns is not None and tau > endpoint_ns)
        ):
            raise ValueError("Repeated, unordered or post-endpoint event")
        seen.add(event_id)
        event = Event(
            dataset,
            tool,
            event_id,
            typ,
            op,
            tau / 1e9,
            (tau - prior) / 1e9,
            source,
            digest,
            capture,
            available,
            basis,
            clock,
        )
        inputs.append(event)
        rul = (endpoint_ns - tau) / 1e9 if endpoint_ns is not None else None
        targets.append(
            ForecastTarget(
                event_id,
                kind,
                rule,
                clock,
                rul,
                typ == "pass_end" and rul is not None and rul > 0,
            )
        )
        prior = tau
    if not inputs:
        raise ValueError("Empty tool chronology")
    if endpoint_ns is not None and (
        endpoint_ns != prior or stop_id != inputs[-1].event_id
    ):
        raise ValueError("Endpoint closure disagrees with chronology")
    limit_ns = endpoint_ns if endpoint_ns is not None else prior
    earlier = (
        [e for e in inputs if e.tau_s < limit_ns / 1e9]
        if endpoint_ns is not None
        else inputs
    )
    last = earlier[-1] if earlier else None
    tail_gap = (limit_ns - round(last.tau_s * 1e9)) / 1e9 if last else limit_ns / 1e9
    tail = dict(
        dataset=dataset,
        tool=tool,
        target_kind=kind,
        endpoint_rule=rule,
        clock_version=clock,
        endpoint_kind="exact" if endpoint_ns is not None else "right_censored",
        final_prefix_event_id=last.event_id if last else None,
        endpoint_event_id=(stop_id + "/declaration") if stop_id else None,
        declaration_after_event_id=stop_id,
        declaration_basis=(
            "first_dulled_inspection_after_pass"
            if dataset == "nonastreda"
            else "retrospective_recorded_life_closure"
        )
        if stop_id
        else None,
        endpoint_s=endpoint_ns / 1e9 if endpoint_ns is not None else None,
        endpoint_gap_s=tail_gap if endpoint_ns is not None else None,
        censor_gap_s=tail_gap if endpoint_ns is None else None,
        closure_output_s=0 if endpoint_ns is not None else None,
    )
    return inputs, targets, tail


def assign_sources(objects):
    """Quarantine cross-unit objects; release same-unit copies only at the latest occurrence."""
    buckets = defaultdict(list)
    for tool, order, source, digest in objects:
        buckets[digest].append((tool, order, source))
    usable, decisions = set(), []
    for digest, records in sorted(buckets.items()):
        members = sorted(records)
        cross = len({r[0] for r in members}) > 1
        if not cross:
            usable.add(members[-1][2])
        if len(members) > 1:
            decisions.append(
                dict(
                    sha256=digest,
                    members=[r[2] for r in members],
                    rule="quarantine_cross_tool" if cross else "latest_logical_member",
                    retained=None if cross else members[-1][2],
                )
            )
    return usable, decisions


def nonastreda(records, clock):
    if clock not in {"non-gap-v1", "non-recorded-v1"}:
        raise ValueError("Unknown clock")
    if len({r["rid"] for r in records}) != len(records):
        raise ValueError("Repeated logical pass ID")
    force, fd = assign_sources(
        (r["tool"], (r["run"], r["block"]), r["rid"], r["hash"]) for r in records
    )
    images, idup = assign_sources(
        (r["tool"], (r["run"], r["block"]), r["image"], r["image_hash"])
        for r in records
        if r["image"]
    )
    results, ledger = [], []
    for tool, group in groupby(
        sorted(records, key=lambda r: (r["tool"], r["run"], r["block"])),
        key=lambda r: r["tool"],
    ):
        full = list(group)
        by_run = defaultdict(list)
        for r in full:
            by_run[r["run"]].append(r)
        elapsed = 0
        history, events = [], []
        endpoint = stop = None
        op = 0
        for run in range(min(by_run), max(by_run) + 1):
            entries = by_run[run]
            if not entries:
                if clock == "non-gap-v1":
                    estimate = round(median(history))
                    for block in range(1, 5):
                        elapsed += estimate
                        op += 1
                        ledger.append(
                            dict(
                                tool=tool,
                                slot=f"{tool}R{run}B{block}",
                                source="prior_recorded_median",
                                prior_count=len(history),
                                prior_range_s=[min(history) / 1e9, max(history) / 1e9],
                                duration_s=estimate / 1e9,
                                tau_s=elapsed / 1e9,
                                clock_version=clock,
                            )
                        )
                continue
            if [r["block"] for r in entries] != [1, 2, 3, 4]:
                raise ValueError(f"Unresolved within-run chronology: {tool} run {run}")
            for r in entries:
                op += 1
                duration = round(r["duration_s"] * 1e9)
                if duration <= 0:
                    raise ValueError("Nonpositive pass duration")
                elapsed += duration
                history.append(duration)
                rid = r["rid"]
                usable = rid in force and r["force_usable"]
                source = rid if usable else None
                ledger.append(
                    dict(
                        tool=tool,
                        slot=rid,
                        source=r["timing_method"],
                        duration_s=duration / 1e9,
                        tau_s=elapsed / 1e9,
                        force_available=usable,
                        clock_version=clock,
                        duration_uncertainty="copy timing proxy"
                        if rid not in force
                        else "trim-derived exposure estimate",
                    )
                )
                if endpoint is not None:
                    continue
                pass_id = rid + "/end"
                events.append(
                    (
                        pass_id,
                        "pass_end",
                        op,
                        elapsed,
                        source,
                        r["hash"] if usable else None,
                        None,
                        None,
                        "completed_pass",
                    )
                )
                if r["label"] == "dulled":
                    endpoint, stop = elapsed, pass_id
                elif r["image"] in images:
                    events.append(
                        (
                            rid + "/image",
                            "inspection",
                            op,
                            elapsed,
                            r["image"],
                            r["image_hash"],
                            None,
                            None,
                            "ordinal_after_pass",
                        )
                    )
        results.append(
            assemble(
                "nonastreda",
                tool,
                events,
                endpoint,
                stop,
                "time_to_observed_dulling",
                "first_recorded_image_label_dulled_v1",
                clock,
            )
        )
    return results, ledger, dict(force=fd, image=idup)


def stamp_ns(value):
    v = np.datetime64(value, "ns")
    if np.isnat(v):
        raise ValueError("Missing wall-clock timestamp")
    return int(v.astype(np.int64))


def matwi(metadata, objects):
    cuts, photos, annotations = {}, {}, []
    for rowno, r in enumerate(metadata, 2):
        tool = f"Set{int(r['Set']):02}"
        for field, time_field in (
            ("SensorFile", "SensorDateTime"),
            ("ImageFile", "ImageDateTime"),
        ):
            if not r[field]:
                continue
            key = r[field].removeprefix("MATWI/")
            if not key.startswith(f"Set{int(r['Set'])}/"):
                raise ValueError("Acquisition identity differs from physical set")
            item = objects[key]
            if field == "SensorFile":
                if key in cuts:
                    raise ValueError("Repeated sensor identity")
                cuts[key] = (
                    tool,
                    item["start_ns"],
                    item["end_ns"],
                    key,
                    item["hash"],
                    item["force_usable"],
                )
            else:
                event = (tool, stamp_ns(r[time_field]), key, item["file_sha256"])
                if key in photos and photos[key] != event:
                    raise ValueError("Conflicting photo acquisition")
                photos[key] = event
        annotations.append(
            dict(csv_line=rowno, tool=tool, insert_id=r.get("InsertID") or None, **r)
        )
    if not {e[0] for e in photos.values()} <= {e[0] for e in cuts.values()}:
        raise ValueError(
            "Image-only physical set has no verifiable recorded-life endpoint"
        )
    force, fd = assign_sources(
        (tool, end, key, h) for tool, start, end, key, h, ok in cuts.values()
    )
    images, idup = assign_sources(photos.values())
    results = []
    for tool in sorted({r[0] for r in cuts.values()}):
        ops = sorted(r for r in cuts.values() if r[0] == tool)
        prev_end = None
        timeline = []
        for _, start, end, key, h, ok in ops:
            if end <= start or (prev_end is not None and start < prev_end):
                raise ValueError(f"Overlapping or invalid recordings for {tool}")
            timeline.append((end, 0, key))
            prev_end = end
        close = ops[-1][2]
        timeline.extend(
            (at, 1, k) for t, at, k, d in photos.values() if t == tool and at < close
        )
        events = []
        tau = op = 0
        for at, order, key in sorted(timeline):
            if order == 0:
                _, start, end, _, h, ok = cuts[key]
                tau += end - start
                op += 1
                visible = ok and key in force
                events.append(
                    (
                        key + "/end",
                        "pass_end",
                        op,
                        tau,
                        key if visible else None,
                        h if visible else None,
                        end,
                        end,
                        "sample_support_end",
                    )
                )
            elif key in images:
                exposure = tau
                if op < len(ops) and at > ops[op][1]:
                    exposure += at - ops[op][1]
                events.append(
                    (
                        key + "/image",
                        "inspection",
                        op,
                        exposure,
                        key,
                        photos[key][-1],
                        at,
                        at,
                        "recorded_capture_assumed_delivery",
                    )
                )
        results.append(
            assemble(
                "matwi",
                tool,
                events,
                tau,
                events[-1][0],
                "remaining_recorded_operation",
                "end_of_recorded_cutting_v1",
                "matwi-inclusive-ns-v1",
            )
        )
    return results, annotations, dict(force=fd, image=idup)
