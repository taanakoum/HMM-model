"""Causal availability decisions. Identifiers stay outside model inputs."""

from dataclasses import dataclass
import hashlib
import json
import math
import numpy as np

SUBSETS = ("F", "I", "T", "FI", "FT", "IT", "FIT")


@dataclass(frozen=True)
class Reading:
    kind: str
    key: str
    capture: float
    payload: object
    delivered: bool = True

    def usable(self):
        if not self.delivered:
            return False
        if not isinstance(self.payload, dict) or "mask" not in self.payload:
            return True
        if np.any(self.payload["mask"]):
            return True
        return self.kind == "F" and np.any(
            np.isfinite(self.payload["absolute"])
            & np.asarray(self.payload["axes"])[:, None]
        )


@dataclass(frozen=True)
class Report:
    key: str
    # Keys are acquisition identities and values are pre-rendered versions for
    # precisely those surviving fields. Never delete fields from an embedding.
    parents: tuple
    variants: dict


@dataclass(frozen=True)
class Event:
    key: str
    op: int
    time: float
    raw: tuple = ()
    report: Report | None = None
    query: bool = True


@dataclass(frozen=True)
class View:
    policy: str
    mode: str = "natural"
    subset: str = "FIT"
    onset: int = 0
    length: int = 0
    hidden: str = ""
    delay: int = 0


class Sampler:
    def __init__(self, key):
        digest = hashlib.sha256(
            json.dumps(key, separators=(",", ":")).encode()
        ).digest()
        self.rng = np.random.default_rng(int.from_bytes(digest[:16], "big"))

    def state(self):
        return self.rng.bit_generator.state

    def restore(self, state):
        self.rng.bit_generator.state = state


def training_view(seed, outer, inner, epoch, tool, index=0):
    key = [seed, outer, inner, epoch, tool, index]
    policy = str(Sampler(key + ["policy-draw"]).rng.choice(["feed", "physical"]))
    sampler = Sampler(key + [policy])
    eta = min(1, (epoch + 1) / 5)
    mode = str(
        sampler.rng.choice(
            ["natural", "permanent", "block", "packet"],
            p=[1 - 0.6 * eta, 0.3 * eta, 0.2 * eta, 0.1 * eta],
        )
    )
    subset = str(sampler.rng.choice(SUBSETS[:-1])) if mode == "permanent" else "FIT"
    return View(policy, mode, subset), sampler


@dataclass
class Packet:
    event: str
    op: int
    time: float
    query: bool
    requested: str
    readings: dict
    ancestry: dict
    interaction: bool


def replay(events, view, sampler=None):
    """Delay by logical operations, deliver before the destination query, retain true clocks."""
    if view.policy not in ("feed", "physical") or view.mode not in (
        "natural",
        "permanent",
        "fixed_block",
        "block",
        "packet",
    ):
        raise ValueError("Unknown source policy or outage mode")
    if view.subset not in ("", *SUBSETS) or view.delay < 0 or view.length < 0:
        raise ValueError("Invalid outage configuration")
    if view.mode in ("packet", "block") and sampler is None:
        raise ValueError("Random replay needs a keyed generator")
    seen_raw = set()
    seen_reports = set()
    assimilated = set()
    acquired = {}
    permitted = set()
    seen_events = set()
    pending = {}
    packets = []
    skipped = []
    previous = 0
    previous_time = 0.0
    block_end = 0
    hidden = ""

    def requested(op, has_packet=True):
        if view.mode == "permanent":
            return view.subset
        if view.mode == "packet":
            return str(sampler.rng.choice(("", *SUBSETS))) if has_packet else ""
        if view.mode == "block" and op < block_end:
            return "".join(k for k in "FIT" if k not in hidden)
        if view.mode == "fixed_block" and view.onset <= op < view.onset + view.length:
            return "".join(k for k in "FIT" if k not in view.hidden)
        return "FIT"

    def deliver(key, op, now, raw, report, mask, query):
        content = {}
        ancestry = {}
        for r in raw:
            if (
                r.kind in mask
                and r.key in permitted
                and r.key not in seen_raw
                and r.usable()
            ):
                content[r.kind] = r
                ancestry[r.kind] = (r.key,)
                seen_raw.add(r.key)
        if report and "T" in mask and report.key not in seen_reports:
            ids = tuple(
                k for k in report.parents if k in permitted and k not in assimilated
            )
            if ids:
                if ids not in report.variants:
                    raise ValueError("Missing report rendering for surviving sources")
                r = report.variants[ids]
                if (
                    r.kind != "T"
                    or not math.isfinite(r.capture)
                    or r.capture > now
                    or r.capture < max(acquired[k][1] for k in ids)
                ):
                    raise ValueError("Invalid report chronology")
                if r.usable():
                    content["T"] = r
                    ancestry["T"] = ids
                    seen_reports.add(report.key)
        roots = {acquired[k][0] for ids in ancestry.values() for k in ids}
        assimilated.update(k for ids in ancestry.values() for k in ids)
        packets.append(
            Packet(
                key,
                op,
                now,
                query,
                mask,
                content,
                ancestry,
                len(content) >= 2 and len(roots) >= 2,
            )
        )

    for e in events:
        if (
            e.key in seen_events
            or e.op < 1
            or e.op < previous
            or e.time < previous_time
            or not math.isfinite(e.time)
        ):
            raise ValueError("Duplicate event or invalid chronology")
        seen_events.add(e.key)
        if (
            e.op != previous
            and view.mode == "block"
            and e.op >= block_end
            and sampler.rng.random() < 0.15
        ):
            hidden = str(sampler.rng.choice(SUBSETS))
            block_end = e.op + int(sampler.rng.choice((1, 3, 5)))
        previous = e.op
        previous_time = e.time
        for due in sorted(k for k in pending if k <= e.op):
            for oldkey, raw, report, original_mask in pending.pop(due):
                deliver(
                    oldkey + "/delayed",
                    e.op,
                    e.time,
                    raw,
                    report,
                    original_mask if view.mode == "packet" else requested(e.op),
                    False,
                )
        new_raw = any(
            r.key not in acquired
            or (r.key in permitted and r.usable() and r.key not in seen_raw)
            for r in e.raw
        )
        new_report = (
            e.report is not None
            and e.report.key not in seen_reports
            and any(k not in assimilated for k in e.report.parents)
        )
        mask = requested(e.op, new_raw or new_report)
        if len({r.kind for r in e.raw}) != len(e.raw):
            raise ValueError(
                "Order multiple objects of one modality as separate events"
            )
        for r in e.raw:
            if (
                r.kind not in "FI"
                or len(r.kind) != 1
                or not r.key
                or not math.isfinite(r.capture)
                or not 0 <= r.capture <= e.time
            ):
                raise ValueError("Invalid source object")
            if r.key in acquired and acquired[r.key] != (r.kind, r.capture):
                raise ValueError("Conflicting acquisition identity")
            if r.key not in acquired:
                acquired[r.key] = (r.kind, r.capture)
                if view.policy == "feed" or r.kind in mask:
                    permitted.add(r.key)
        report = e.report
        if report and (
            not report.parents
            or len(set(report.parents)) != len(report.parents)
            or any(k not in acquired for k in report.parents)
        ):
            raise ValueError("Unacquired report dependency")
        raw = e.raw
        if view.delay:
            images = tuple(r for r in raw if r.kind == "I")
            raw = tuple(r for r in raw if r.kind != "I")
            # A later delivery carries the same shift as its parent image.
            # Resolve ancestry from acquisition history, including when the raw
            # image feed is unavailable but its separately delivered report exists.
            move_report = report is not None and any(
                k in permitted and acquired[k][0] == "I" for k in report.parents
            )
            if images or move_report:
                pending.setdefault(e.op + view.delay, []).append(
                    (e.key, images, report if move_report else None, mask)
                )
            if move_report:
                report = None
        deliver(e.key, e.op, e.time, raw, report, mask, e.query)
    if view.mode == "fixed_block" and previous < view.onset:
        skipped.append("onset_not_reached")
    if pending:
        skipped.append(
            f"{sum(map(len, pending.values()))}_deliveries_beyond_last_operation"
        )
    return packets, skipped
