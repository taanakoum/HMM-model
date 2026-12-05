"""Fit the fixed observation map after direct-phase selection, on source tools only."""

import json
import torch
from wp01.acquire import sha, write_json
from .batch import pack
from .fusion import Fusion
from .pilot import CFG, OUT, cohort, suites, real_replay, source_reference
from .replay import replay


def fit_map(groups, units, width=16):
    if not units or set(groups) != set(units) or len(set(units)) != len(units):
        raise ValueError(
            "Observation-map inputs differ from declared source-training units"
        )
    eligible = [u for u in units if any(len(h) for h in groups[u].values())]
    if not eligible:
        raise ValueError("No fresh source observations")
    xs = []
    weights = []
    counts = {}
    for u in units:
        counts[u] = {v: len(h) for v, h in groups[u].items()}
        n = sum(c > 0 for c in counts[u].values())
        for v, h in groups[u].items():
            if not len(h):
                continue
            h = h.detach().double()
            if h.ndim != 2 or not h.isfinite().all():
                raise ValueError("Invalid fresh fusion observations")
            xs.append(h)
            weights.append(h.new_full((len(h),), 1 / (len(eligible) * n * len(h))))
    x = torch.cat(xs)
    w = torch.cat(weights)
    w = w / w.sum()
    mu = w @ x
    _, s, vt = torch.linalg.svd(w.sqrt()[:, None] * (x - mu), full_matrices=False)
    eigen = s[:width].square()
    tol = max(1e-10, 1e-6 * float(eigen[0]))
    if len(eigen) < width or float(eigen[-1]) <= tol:
        raise ValueError(
            f"Insufficient source observation rank for {width} coordinates"
        )
    basis = vt[:width].T.contiguous()
    sign = basis[basis.abs().argmax(0), torch.arange(width)].sign()
    return dict(
        mu=mu,
        V=basis * sign,
        eigenvalues=eigen,
        tolerance=tol,
        fit_scope=list(units),
        condition_counts=counts,
    )


def project(data, h, fresh):
    out = h.new_zeros((*h.shape[:-1], len(data["eigenvalues"])), dtype=torch.float64)
    out[fresh] = ((h[fresh].double() - data["mu"]) @ data["V"]) / data[
        "eigenvalues"
    ].sqrt()
    return out


def main():
    torch.set_num_threads(2)
    train, _ = cohort(0, CFG["train_tools"])
    units = list(train)
    fb = source_reference(train)
    run = json.loads((OUT / "result.json").read_bytes())
    record = {}
    for arm, info in run["fits"].items():
        path = OUT / f"{arm}.pt"
        if sha(path) != info["sha256"]:
            raise ValueError("Incompatible frozen fusion checkpoint")
        model = Fusion(arm)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.requires_grad_(False).eval()
        groups = {u: {} for u in units}
        ids = {u: {} for u in units}
        with torch.no_grad():
            for name, view in suites():
                for start in range(0, len(units), 4):
                    batch_units = units[start : start + 4]
                    packets = [replay(train[u], view)[0] for u in batch_units]
                    out = model(pack(packets, fb))
                    for i, u in enumerate(batch_units):
                        active = out["active"][i]
                        groups[u][name] = out["h"][i, active]
                        ids[u][name] = [
                            p.event for p, on in zip(packets[i], active.tolist()) if on
                        ]
        data = fit_map(groups, units)
        data.update(
            checkpoint_sha256=sha(path),
            precision="float64",
            support_scope=[],
            query_scope=[],
            fresh_event_ids=ids,
        )
        dest = OUT / f"{arm}-observation.pt"
        torch.save(data, dest)
        record[arm] = dict(
            sha256=sha(dest),
            smallest_eigenvalue=float(data["eigenvalues"][-1]),
            rank_tolerance=data["tolerance"],
            fresh_events=sum(
                sum(c.values()) for c in data["condition_counts"].values()
            ),
            empty_conditions=sum(
                sum(v == 0 for v in c.values())
                for c in data["condition_counts"].values()
            ),
        )
        if arm == "F1" and real_replay(model, fb) != run["real_source_masks"]:
            raise ValueError("Real replay masks changed")
    write_json(OUT / "observations.json", record)
    print(record)


if __name__ == "__main__":
    main()
