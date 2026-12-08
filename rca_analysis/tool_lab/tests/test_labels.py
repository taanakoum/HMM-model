"""Property tests of the label builder (LABEL_REGISTRATION.md 10.4.6) and its smoothing functions."""

import numpy as np

from rca_analysis.tool_lab import smoothing as SM
from rca_analysis.tool_lab.tests import require


def _hyp():
    require("hypothesis")
    from hypothesis import given, settings, strategies as st
    return given, settings, st


def _trajectory(rng, n):
    t = np.cumsum(rng.uniform(80, 120, n))
    y = 30 + 40 * (t / 1000) ** rng.choice(SM.C_GRID) + rng.normal(0, 8, n)
    return t, y


def test_pav_equals_sklearn_isotonic():
    given, settings, st = _hyp()

    @settings(max_examples=80, deadline=None)
    @given(st.integers(2, 60), st.integers(0, 10_000))
    def prop(n, seed):
        y = np.random.default_rng(seed).normal(size=n).cumsum()
        assert np.allclose(SM.pav(y), SM.iso(np.arange(n, dtype=float), y))
    prop()


def test_crossing_is_monotone_in_threshold():
    given, settings, st = _hyp()

    @settings(max_examples=60, deadline=None)
    @given(st.integers(5, 50), st.integers(0, 10_000), st.sampled_from(sorted(SM.METHODS)))
    def prop(n, seed, method):
        t, y = _trajectory(np.random.default_rng(seed), n)
        prev = -np.inf
        for w in (60.0, 80.0, 100.0, 120.0):
            e = SM.endpoint(t, y, w, method)
            if e is None:
                break  # once censored, every higher threshold is censored too
            assert e >= prev - 1e-9
            prev = e
    prop()


def test_endpoint_invariant_to_row_order():
    given, settings, st = _hyp()

    @settings(max_examples=60, deadline=None)
    @given(st.integers(5, 50), st.integers(0, 10_000), st.sampled_from(sorted(SM.METHODS)))
    def prop(n, seed, method):
        rng = np.random.default_rng(seed)
        t, y = _trajectory(rng, n)
        p = rng.permutation(n)
        a, b = SM.endpoint(t, y, 90.0, method), SM.endpoint(t[p], y[p], 90.0, method)
        assert (a is None and b is None) or abs(a - b) < 1e-9
    prop()


def test_isotonic_endpoint_ignores_later_readings_at_or_above_threshold():
    given, settings, st = _hyp()

    @settings(max_examples=60, deadline=None)
    @given(st.integers(5, 40), st.integers(0, 10_000))
    def prop(n, seed):
        rng = np.random.default_rng(seed)
        t, y = _trajectory(rng, n)
        w = 90.0
        e = SM.endpoint(t, y, w, "iso")
        if e is None or y[-1] < y.max():  # appended readings must not undercut the running fit
            return
        t2 = np.r_[t, t[-1] + np.cumsum(rng.uniform(80, 120, 5))]
        y2 = np.r_[y, y.max() + rng.uniform(0, 50, 5)]
        assert abs(SM.endpoint(t2, y2, w, "iso") - e) < 1e-9
    prop()


def test_power_endpoint_can_depend_on_readings_after_the_threshold():
    """Documents a limitation (reported in VERIFY.json as run_past_W_dependence_s): the global power fit
    uses the whole trajectory, so readings long after W can move the crossing."""
    t = np.arange(1, 41) * 100.0
    y = 20 + 25 * (t / 1000)
    later_t = np.arange(41, 61) * 100.0
    e1 = SM.endpoint(t, y, 90.0, "power")
    e2 = SM.endpoint(np.r_[t, later_t], np.r_[y, 20 + 25 * (later_t / 1000) ** 2 / 4], 90.0, "power")
    assert e1 is not None and e2 is not None and abs(e1 - e2) > 1.0


def test_censoring_rule_needs_a_reading_at_threshold():
    from rca_analysis.tool_lab import labels_build as LB  # noqa: F401  (rule lives in build(); checked on data)
    t = np.arange(1, 11) * 100.0
    y = np.linspace(20, 85, 10)
    assert SM.endpoint(t, y, 90.0, "iso") is None  # isotonic never exceeds the max reading


def test_subsample_sd_zero_for_noise_free_linear_wear():
    t = np.arange(1, 41) * 100.0
    y = 10 + 30 * t / 1000
    sd, n = SM.subsample_sd(t, y, 70.0, "power", reps=30)
    assert n == 30 and sd < 1e-6
