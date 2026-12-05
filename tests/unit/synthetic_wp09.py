"""Tiny synthetic tools in the exact WP09 trainer formats (Series, Events, fold, tails, labels).

Lets wp09.train.fit_and_forecast run end to end on a laptop without the Ruche feature caches.
Each tool has force + its report text at most pass ends (some missing, like Nonastreda's copied recordings) and a photo
after every second pass. Force level and photo content drift with the fraction of life used.
"""

import numpy as np

from wp02.data import Series
from wp05.pilot import payload
from wp05.replay import Event, Reading, Report


def tool(name, life_s, n_pass, seed, context, missing_every=4):
    rng = np.random.default_rng(seed)
    dur = life_s / (n_pass + 0.5)
    ids, ops, tau, absolute, joint, fh = [], [], [], [], [], []
    events = []
    labels = {}
    for i in range(1, n_pass + 1):
        t = i * dur
        frac = t / life_s
        eid = f"{name}/p{i}"
        a = np.full((3, 8), 0.5) + frac + rng.normal(0, 0.05, (3, 8))
        has_force = i % missing_every != 0
        ids.append(eid)
        ops.append(i)
        tau.append(t)
        absolute.append(a if has_force else np.full((3, 8), np.nan))
        joint.append(rng.normal(0, 0.1, 12) if has_force else np.full(12, np.nan))
        fh.append(f"h-{name}-{i}" if has_force else "")
        raw = ()
        report = None
        if has_force:
            x = (rng.normal(0, 1, (3, 4, 256)) + frac).astype(np.float32)
            key = f"h-{name}-{i}"
            raw = (Reading("F", key, t, payload(
                "F", x, np.ones((3, 4), bool), quality=np.zeros(5), absolute=a, joint=joint[-1],
                axes=np.ones(3, bool))),)
            # co-generated report text (as wp06.train_multimodal_history builds it): parent = the force recording
            txt = (rng.normal(0, 1, (1, 1024)) + frac).astype(np.float32)
            r = Reading("T", eid + "/report", t, payload("T", txt, np.ones(1, bool), quality=np.zeros(5)))
            report = Report(r.key, (key,), {(key,): r})
        events.append(Event(eid, i, t, raw, report))
        labels[eid] = life_s - t
        if i % 2 == 0:
            img = (rng.normal(0, 1, (9, 384)) + 2 * frac).astype(np.float32)
            events.append(Event(eid + "/image", i, t, (Reading("I", f"img-{name}-{i}", t, payload(
                "I", img, np.ones(9, bool), quality=np.zeros(5))),), query=False))
    n = len(ids)
    s = Series(ids=np.array(ids), operation=np.array(ops), tau=np.array(tau), absolute=np.array(absolute),
               joint=np.array(joint), image=np.full((n, 19), np.nan), force_hash=np.array(fh),
               image_hash=np.array([""] * n), image_new_operation=np.full(n, -1), context=np.asarray(context, float))
    return s, events, {"endpoint_s": float(life_s), "endpoint_kind": "exact"}, labels


def cohort(n_tools=7, matwi_like=True, n_pass=14):
    """Returns fold, series, tails, labels, events (all tools; labels for every tool)."""
    names = [f"S{i:02d}" for i in range(n_tools)]
    series, events, tails, labels = {}, {}, {}, {}
    for i, u in enumerate(names):
        life = 1500.0 + 150 * i
        # Speed/feed/depth + CK45/RVS/unknown flags; the last two tools are the 'RVS304' group.
        ctx = ([120 + 10 * i, 0.05, 1.0, float(i < n_tools - 2), float(i >= n_tools - 2), 0.0] if matwi_like
               else [np.nan, np.nan, np.nan, 0.0, 0.0, 1.0])
        series[u], events[u], tails[u], lab = tool(u, life, n_pass, 100 + i, ctx)
        labels.update(lab)
    train, test = names[:-2], names[-2:]
    inner = [{"validation": [train[r % len(train)]]} for r in range(4)]
    fold = {"train": train, "test": test, "inner": inner}
    return fold, series, tails, labels, events


TINY = {"fusion": 2, "hmm": 2, "expert": 2, "joint": 1}
