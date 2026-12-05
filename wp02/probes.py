"""Tool-balanced probes and the narrowly scoped scalar adaptation experiment."""

from dataclasses import dataclass

import numpy as np

from .features import fallback_reference, replay


def design(series, arm, fallback):
    n = len(series.ids)
    values = []
    flags = []
    if arm in {
        "context_only",
        "usage_context",
        "usage_image",
        "usage_abs",
        "usage_rel",
    }:
        values.append(np.broadcast_to(series.context[:3], (n, 3)))
        flags.append(np.broadcast_to(series.context[3:], (n, 3)))
    if arm.startswith("usage_"):
        values.append(series.tau[:, None] / 100)
    if arm == "mask_only":
        flags.append(np.c_[series.force_hash != "", series.image_hash != ""])
    elif arm in {"image", "usage_image"}:
        values.append(series.image)
    elif arm in {"force_abs", "usage_abs", "force_rel", "usage_rel"}:
        if arm.endswith("_rel"):
            physical, mode = replay(
                series.operation, series.absolute, series.joint, fallback
            )
            values.append(physical)
            flags.append(mode)
        else:
            values.append(
                np.column_stack((series.absolute.reshape(n, 24), series.joint))
            )
    return (
        np.hstack(values) if values else np.empty((n, 0)),
        np.hstack(flags) if flags else np.empty((n, 0)),
    )


@dataclass(frozen=True)
class Scaler:
    mean: np.ndarray
    scale: np.ndarray
    supported: np.ndarray

    @classmethod
    def fit(cls, blocks):
        # Each eligible tool contributes one within-tool mean and second moment per field.
        means = []
        squares = []
        counts = []
        for x in blocks:
            good = np.isfinite(x)
            clean = np.where(good, x, 0.0)
            count = good.sum(axis=0)
            means.append(clean.sum(axis=0) / np.maximum(count, 1))
            squares.append((clean**2).sum(axis=0) / np.maximum(count, 1))
            counts.append(count > 0)
        units = np.sum(counts, axis=0)
        mean = np.sum(means, axis=0) / np.maximum(units, 1)
        var = np.sum(squares, axis=0) / np.maximum(units, 1) - mean**2
        return cls(mean, np.maximum(np.sqrt(np.maximum(0, var)), 1e-4), units > 0)

    def apply(self, x, flags):
        known = np.isfinite(x) & self.supported
        z = (np.where(known, x, self.mean) - self.mean) / self.scale
        return np.hstack((z, known, flags))


@dataclass(frozen=True)
class Probe:
    arm: str
    fallback: np.ndarray
    scaler: Scaler
    coef: np.ndarray
    intercept: float
    units: tuple

    def predict(self, series):
        x, flags = design(series, self.arm, self.fallback)
        return self.intercept + self.scaler.apply(x, flags) @ self.coef


def fit_probe(series, labels, arm, penalty):
    if set(series) != set(labels) or not series or penalty <= 0:
        raise ValueError("Source observations and allowed fitting labels must agree")
    fallback = (
        fallback_reference(series.values())
        if arm.endswith("_rel")
        else np.full((3, 8), np.nan)
    )
    blocks = []
    bits = []
    targets = []
    weights = []
    for u, s in series.items():
        if not set(labels[u]) <= set(s.ids) or not all(
            np.isfinite(y) and y > 0 for y in labels[u].values()
        ):
            raise ValueError("Ineligible or foreign fitting labels")
        indices = np.array(
            [i for i, e in enumerate(s.ids) if e in labels[u]], dtype=int
        )
        if not len(indices):
            raise ValueError(f"No eligible training observations for {u}")
        x, flags = design(s, arm, fallback)
        blocks.append(x[indices])
        bits.append(flags[indices])
        targets.extend(labels[u][s.ids[i]] / 100 for i in indices)
        weights.extend([1 / (len(series) * len(indices))] * len(indices))
    scaler = Scaler.fit(blocks)
    X = np.vstack([scaler.apply(x, f) for x, f in zip(blocks, bits, strict=True)])
    w = np.array(weights)
    y = np.array(targets)
    xbar = w @ X
    ybar = w @ y
    X = X - xbar
    gram = X.T @ (w[:, None] * X)
    coef = np.linalg.solve(gram + penalty * np.eye(len(xbar)), X.T @ (w * (y - ybar)))
    return Probe(
        arm, fallback, scaler, coef, float(ybar - xbar @ coef), tuple(sorted(series))
    )


def support_bias(allowed_ids, support_labels, predictions, penalty):
    if set(support_labels) != set(allowed_ids) or set(predictions) != set(allowed_ids):
        raise ValueError("Adaptation accepts only the registered support event IDs")
    if len(allowed_ids) == 0 or penalty < 0:
        raise ValueError("Missing support or invalid penalty")
    return sum(support_labels[e] / 100 - predictions[e] for e in allowed_ids) / (
        len(allowed_ids) + penalty
    )


def episode(s, eligible_ids):
    support = np.flatnonzero((s.operation <= 10) & np.isin(s.ids, eligible_ids))
    embargo = np.flatnonzero((s.operation >= 11) & (s.operation <= 12))
    query = np.flatnonzero((s.operation >= 13) & np.isin(s.ids, eligible_ids))

    # A retained pre-query image is legal history. Compare acquisition hashes only for
    # force windows or newly delivered images, never count retained memory as a new packet.
    def content(indices):
        force = set(s.force_hash[indices]) - {""}
        lo, hi = (1, 10) if indices is support else (13, np.inf)
        fresh = (s.image_new_operation[indices] >= lo) & (
            s.image_new_operation[indices] <= hi
        )
        return force | (set(s.image_hash[indices][fresh]) - {""})

    if content(support) & content(query):
        raise ValueError("Acquisition reused as new evidence across support/query")
    return support, embargo, query


def metrics(pred, truth):
    err = np.asarray(pred) - np.asarray(truth)
    if not len(err) or not np.isfinite(err).all():
        raise ValueError("Invalid scored prediction")
    return dict(
        MAE=float(np.mean(abs(err))),
        signed_bias=float(np.mean(err)),
        MSE=float(np.mean(err**2)),
    )
