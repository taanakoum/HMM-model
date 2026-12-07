"""RCA IT-026: stacked point forecast of the neural mixture with the ridge control (H-014, IT-025).

The neural model overfits its few fit tools; the tool-balanced ridge control on the same label-free inputs (registered
usage_abs design: tool context, tau/100, the current pass's 24 per-axis + 12 cross-axis force descriptors; wp02.probes)
keeps transferable signal. The architecture option {"stack_ridge": w} makes the scored point forecast

    mean = w * neural expected value + (1 - w) * max(0, ridge),

with the ridge fitted in closed form on the fit's own fit tools (their training labels only; never a monitor,
validation or test label) with the registered control's penalty, and w fixed in the configuration (never tuned on
validation tools). The ridge input of an event is causal: the event's own reading and clock only; when a view hides the
event's force reading, its descriptor columns count as unknown (mean-imputed with known = 0, as for a missing pass).
The expected value of the mixture is kept in "neural_mean" and the ridge forecast in "ridge"; passage, quantiles,
NLL inputs and every other output are unchanged.
"""
import numpy as np

from wp02.probes import Probe, Scaler, design, fit_probe

ARM = "usage_abs"
PENALTY = 0.1  # the registered ridge control (wp09/score.py baselines)
N_FIXED = 4  # design columns before the force descriptors: 3 context values + tau/100


def _json(a):
    """Array -> strict-JSON list: NaN (unknown by design) becomes null. RCA IT-028: the result writer
    (wp01.acquire.write_json, allow_nan=False) refused the NaN entries and every IT-027 fit crashed while saving."""
    a = np.asarray(a, float)
    if np.isinf(a).any():
        raise ValueError("ridge stack parameters must not be infinite")

    def conv(x):
        return [conv(v) for v in x] if isinstance(x, list) else (None if x != x else float(x))
    return conv(a.tolist())  # RCA IT-029: nested lists keep the shape (the fallback is axis x descriptor)


def _array(v):
    """Inverse of _json: null -> NaN, same shape."""
    def conv(x):
        return [conv(y) for y in x] if isinstance(x, list) else (np.nan if x is None else x)
    return np.array(conv(v), float)


def stack_weight(options):
    """Weight of the neural forecast, or None when the architecture does not stack."""
    w = options.get("stack_ridge")
    if w is None:
        return None
    w = float(w)
    if not 0.0 <= w <= 1.0:
        raise ValueError(f"stack_ridge weight must lie in [0, 1], got {w}")
    return w


class RidgeStack:
    def __init__(self, probe, weight):
        self.probe, self.weight = probe, float(weight)

    @classmethod
    def fit(cls, series, labels, tools, weight):
        """Ridge control on `tools` with their own labels only (event id -> RUL seconds)."""
        lab = {}
        for u in tools:
            lab[u] = {e: float(labels[str(e)]) for e in series[u].ids
                      if str(e) in labels and labels[str(e)] is not None and np.isfinite(labels[str(e)])
                      and labels[str(e)] > 0}
        return cls(fit_probe({u: series[u] for u in tools}, lab, ARM, PENALTY), weight)

    def params(self):
        p = self.probe
        intercept = float(p.intercept)
        if not np.isfinite(intercept):
            raise ValueError("ridge stack intercept must be finite")
        return dict(arm=p.arm, penalty=PENALTY, weight=self.weight, units=list(p.units), intercept=intercept,
                    coef=_json(p.coef), fallback=_json(p.fallback),
                    scaler=dict(mean=_json(p.scaler.mean), scale=_json(p.scaler.scale),
                                supported=[bool(v) for v in np.asarray(p.scaler.supported).ravel()]))

    @classmethod
    def from_params(cls, d):
        sc = Scaler(_array(d["scaler"]["mean"]), _array(d["scaler"]["scale"]),
                    np.array(d["scaler"]["supported"], bool))
        probe = Probe(d["arm"], _array(d["fallback"]), sc, _array(d["coef"]),
                      float(d["intercept"]), tuple(d["units"]))
        return cls(probe, d["weight"])

    def ridge(self, s, events, force_visible):
        """Ridge forecast (seconds, >= 0) at `events` of series `s`; force columns unknown where not visible."""
        x, flags = design(s, ARM, self.probe.fallback)
        index = {str(e): i for i, e in enumerate(s.ids)}
        rows = np.array([index[str(e)] for e in events], dtype=int)
        x, flags = np.array(x[rows], float), np.asarray(flags[rows])
        x[~np.asarray(force_visible, bool), N_FIXED:] = np.nan
        return np.maximum(0.0, 100 * (self.probe.intercept + self.probe.scaler.apply(x, flags) @ self.probe.coef))

    def point(self, neural, ridge):
        return self.weight * np.asarray(neural, float) + (1 - self.weight) * np.asarray(ridge, float)


def force_visible(trace, idx):
    """Whether each query point's own force reading is delivered in this view (the trace's realized readings)."""
    return [("F" in trace[j].readings) for j in idx]


def apply(stack, s, events, visible, neural):
    """(point forecast, ridge) for one tool and view; the neural expected value and None without a stack."""
    if stack is None:
        return np.asarray(neural, float), None
    r = stack.ridge(s, events, visible)
    return stack.point(neural, r), r
