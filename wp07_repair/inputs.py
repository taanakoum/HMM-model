"""Contract-defined operating settings, real Mantis tokens and measured quality."""

import json
from dataclasses import replace

import numpy as np
import torch
from torch import nn
from wp01.acquire import sha
from wp06.train_multimodal_history import multimodal_events
from wp06.multimodal_features import OUT as MM
from .warning import OUT


class Conditions(nn.Module):
    def __init__(self, source):
        super().__init__()
        raw = torch.as_tensor(np.stack(source), dtype=torch.float32)[:, :3]
        present = raw.isfinite()
        avg = torch.where(present, raw, 0).sum(0) / present.sum(0).clamp_min(1)
        sd = (
            torch.where(present, (raw - avg).square(), 0).sum(0)
            / present.sum(0).clamp_min(1)
        ).sqrt()
        self.register_buffer("avg", avg)
        self.register_buffer("sd", torch.where(sd > 1e-4, sd, torch.ones_like(sd)))
        self.register_buffer("fitted", present.any(0))
        self.material = nn.Embedding(4, 4)
        self.project = nn.Sequential(nn.Linear(10, 16), nn.GELU())

    def forward(self, values):
        raw = torch.as_tensor(np.stack(values), dtype=self.avg.dtype)
        x = raw[:, :3]
        known = x.isfinite() & self.fitted
        z = torch.where(known, (x - self.avg) / self.sd, 0)
        # CK45, RVS304, another declared material, UNKNOWN.
        ids = torch.where(
            raw[:, 3] > 0,
            0,
            torch.where(raw[:, 4] > 0, 1, torch.where(raw[:, 5] > 0, 3, 2)),
        )
        return self.project(torch.cat([z, known, self.material(ids)], 1))


def events_for(ds, s, through_event=None):
    previous = json.loads((MM / "features/manifest.json").read_bytes())
    events = multimodal_events(ds, s, previous, through_event=through_event)
    root = OUT / "features"
    from wp02.data import Release

    manifest_path = root / "manifest.json"
    if ds == "nonastreda" and not manifest_path.exists():
        manifest_path = root / "nonastreda-manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if (
        manifest["extractor"] != sha(OUT.parents[1] / "wp07_repair/features.py")
        or manifest["upstream"] != sha(MM / "features/manifest.json")
        or manifest["release"] != Release().root.name
    ):
        raise ValueError("Incompatible real-feature manifest")
    for u, es in events.items():
        path = root / f"{ds}-{u}.npz"
        if sha(path) != manifest["files"][path.name]:
            raise ValueError("Changed force or quality feature artifact")
        with np.load(path) as f:
            force = {
                e: (x, mask, q, t)
                for e, x, mask, q, t in zip(
                    f["ids"], f["tokens"], f["masks"], f["qf"], f["qt"], strict=True
                )
            }
            image = dict(zip(f["images"], f["qi"], strict=True))
        out = []
        for e in es:
            raw = []
            for r in e.raw:
                if r.kind == "F":
                    x, mask, q, _ = force[e.key]
                    raw.append(
                        replace(r, payload=dict(r.payload, x=x, mask=mask, quality=q))
                    )
                else:
                    raw.append(
                        replace(r, payload=dict(r.payload, quality=image[e.key]))
                    )
            report = e.report
            if report is not None:
                assert set(report.parents) == {r.key for r in raw if r.kind == "F"}
                v = {
                    k: replace(r, payload=dict(r.payload, quality=force[e.key][3]))
                    for k, r in report.variants.items()
                }
                assert all(r.capture == e.time for r in v.values())
                report = replace(report, variants=v)
            out.append(replace(e, raw=tuple(raw), report=report))
        events[u] = out
    return events
