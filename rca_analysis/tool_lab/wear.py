"""Wear observations and wear-threshold labels (LABEL_REGISTRATION.md section 1)."""

import csv
from dataclasses import dataclass

import numpy as np

from . import common
from .labels_alt import crossing, isotonic

FLANK_TYPES = {"flank_wear", "flank_wear+adhesion"}
PRIMARY = {"nonastreda": 110.0, "matwi": 200.0}
GRID = {"nonastreda": (90.0, 110.0, 130.0), "matwi": (150.0, 200.0, 250.0)}


def observations(ds, data, all_types=False):
    """{tool: {event_id: wear_um}} keyed to pass-end events of `data` (extended data for Nonastreda)."""
    raw = common.raw_root()
    known = {e: u for u, d in data.items() for e in d.ids}
    out = {u: {} for u in data}
    if ds == "nonastreda":
        with open(raw / "raw/nonastreda/labels_reg.csv", newline="") as f:
            for row in csv.DictReader(f):
                e = row["id"] + "/end"
                if e in known and row["flank_wear"] not in ("", "nan"):
                    out[known[e]][e] = float(row["flank_wear"])
    else:
        with open(raw / "extracted/matwi/labels.csv", newline="") as f:
            for row in csv.DictReader(f):
                e = row["SensorFile"].removeprefix("MATWI/") + "/end"
                if e in known and row["wear"] not in ("", "nan") and (all_types or row["type"] in FLANK_TYPES):
                    out[known[e]][e] = float(row["wear"])
    return out


def series(d, obs):
    """(tau, wear) arrays of a tool's readings in event order."""
    pts = [(t, obs[e]) for e, t in zip(d.ids, d.tau) if e in obs]
    return (np.array([p[0] for p in pts]), np.array([p[1] for p in pts])) if pts else (np.empty(0), np.empty(0))


@dataclass(frozen=True)
class Endpoint:
    time: float  # crossing time T_W, or censoring time C (last observed tau) when censored
    event: bool  # True = crossed (exact), False = right-censored


def endpoints(data, obs, w, interpolate=True):
    out = {}
    for u, d in data.items():
        t, y = series(d, obs[u])
        if len(t) < 2:
            continue
        fit = isotonic(t, y)
        if interpolate:
            c = crossing(t, fit, w)
        else:
            hit = np.flatnonzero(y >= w)
            c = float(t[hit[0]]) if len(hit) else None
        out[u] = Endpoint(c, True) if c is not None else Endpoint(float(d.tau[-1]), False)
    return out


def residual_labels(data, ends):
    """{tool: {event_id: (residual_s, event)}}: events before T_W (exact) or all events (censored, lower bound)."""
    out = {}
    for u, e in ends.items():
        d = data[u]
        out[u] = {i: (float(e.time - t), e.event) for i, t in zip(d.ids, d.tau) if t < e.time}
    return out


def exact_only(res):
    """Plain {tool: {event_id: rul}} for uncensored tools (what regression arms can train / be scored on)."""
    return {u: {e: r for e, (r, ev) in v.items()} for u, v in res.items() if v and next(iter(v.values()))[1]}


def km_median(times, events):
    """Kaplan-Meier median lifetime (right-censored); the last observed time if S never drops to 0.5."""
    t = np.asarray(times, float)
    ev = np.asarray(events, bool)
    s = 1.0
    for x in np.unique(t[ev]):
        at_risk = (t >= x).sum()
        s *= 1 - ((t == x) & ev).sum() / at_risk
        if s <= 0.5:
            return float(x)
    return float(t.max())
