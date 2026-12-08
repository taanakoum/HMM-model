"""Follow-up 3C: does the endpoint definition create part of the per-tool offset? (registered in README.md)

Current labels: Nonastreda first "dulled" image; MATWI end of recording.
Alternative:    first time measured flank wear (isotonic in cumulative cutting time) reaches W;
                Nonastreda W = largest wear reached by every outer-training tool, MATWI W = 200 um.
Also: flank wear itself as the target (state estimation), scored across tools.
Labels are read only as targets; the features stay the P arm's label-free design.
"""

import csv

import numpy as np

from . import common, harness as H, hierarchy

MATWI_W = 200.0


def wear_table(ds, data):
    """{tool: {event_id: wear_um}} from the raw expert wear files, keyed to the pass-end events."""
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
                if e in known and row["wear"] not in ("", "nan"):
                    out[known[e]][e] = float(row["wear"])
    return out


def isotonic(tau, wear):
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(increasing=True).fit_transform(tau, wear)


def crossing(tau, fit, w):
    """First time the monotone wear curve reaches w (linear between passes); None if never (censored)."""
    hit = np.flatnonzero(fit >= w)
    if not len(hit):
        return None
    i = hit[0]
    if i == 0 or fit[i] == fit[i - 1]:
        return float(tau[i])
    return float(tau[i - 1] + (w - fit[i - 1]) * (tau[i] - tau[i - 1]) / (fit[i] - fit[i - 1]))


def curves(data, wear):
    out = {}
    for u, d in data.items():
        ev = [(d.tau[i], wear[u][e]) for i, e in enumerate(d.ids) if e in wear[u]]
        if len(ev) >= 2:
            t, w = np.array(ev).T
            out[u] = (t, isotonic(t, w))
    return out


def threshold_labels(data, curve, w):
    """{tool: {event_id: endpoint - tau}} for uncensored tools; plus {tool: endpoint or None}."""
    labels, ends = {}, {}
    for u, d in data.items():
        end = crossing(*curve[u], w) if u in curve else None
        ends[u] = end
        if end is not None:
            labels[u] = {e: float(end - t) for e, t in zip(d.ids, d.tau) if t < end}
    return labels, ends


def restrict(fold, tools):
    keep = set(tools)
    inner = [dict(train=[t for t in r["train"] if t in keep], validation=[t for t in r["validation"] if t in keep])
             for r in fold["inner"]]
    return dict(train=[t for t in fold["train"] if t in keep], inner=[r for r in inner if r["train"] and r["validation"]])


def describe(ds, data, labels, fold, audit):
    """Lifetime spread, elapsed-life control, P arm, skill and ICC for one label definition."""
    tools = [u for u in fold["train"] if labels.get(u)]
    f = restrict(fold, tools)
    life = {u: np.mean([data[u].tau[list(data[u].ids).index(e)] + y for e, y in labels[u].items()]) for u in tools}
    L = np.array([life[u] for u in tools])
    el = {}
    for rot in f["inner"]:
        lbar = np.mean([life[u] for u in rot["train"]])
        for u in rot["validation"]:
            idx, y = H.labelled(data[u], labels[u])
            el.setdefault(u, []).append(np.mean(np.abs(np.maximum(lbar - data[u].tau[idx], 0) - y)))
    elapsed = float(np.mean([np.mean(v) for v in el.values()]))
    rows = H.run_arm(ds, data, labels, f, "P", audit)
    p = H.equal_tool(rows)
    icc = None
    try:
        v = hierarchy.run(ds, data, labels, f)["variance"]
        icc = v["icc"]
    except Exception as e:  # noqa: BLE001 - descriptive extra; report why it is missing
        icc = f"n/a ({type(e).__name__})"
    return dict(tools=len(tools), lifetime_min=float(L.min()), lifetime_max=float(L.max()),
                lifetime_cv=float(L.std() / L.mean()), elapsed_mae=elapsed, P_mae=p, skill=1 - p / elapsed, icc=icc)


def wear_target(ds, data, wear, fold, audit):
    tools = [u for u in fold["train"] if len(wear.get(u, {})) >= 3]
    f = restrict(fold, tools)
    out = {}
    for arm in ("constant", "P"):
        rows = H.run_arm(ds, data, wear, f, arm, audit)
        y = np.concatenate([r["true"] for r in rows])
        pr = np.concatenate([r["pred"] for r in rows])
        out[arm] = dict(equal_tool_mae_um=H.equal_tool(rows), r2=float(1 - np.mean((y - pr) ** 2) / np.var(y)))
    out["tools"] = len(tools)
    return out


def run(ds, data, labels, fold, audit=None):
    audit = audit or H.Audit()
    wear = wear_table(ds, data)
    curve = curves(data, wear)
    if ds == "nonastreda":
        w = float(min(curve[u][1].max() for u in fold["train"] if u in curve))
    else:
        w = MATWI_W
    alt, ends = threshold_labels(data, curve, w)
    return dict(threshold_um=w, censored=sorted(u for u in fold["train"] if ends.get(u) is None),
                wear_events=int(sum(len(v) for v in wear.values())),
                current=describe(ds, data, labels, fold, audit),
                wear_threshold=describe(ds, data, alt, fold, audit),
                wear_target=wear_target(ds, data, wear, fold, audit))
