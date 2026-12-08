"""Hypothesis property tests of pipeline invariants (read-only on the pipeline).

These are candidates for tests/unit/ through an RCA iteration on Ruche; here they only exercise the
current code. Causality, reference window, splits and first-passage monotonicity.
"""

from types import SimpleNamespace

import numpy as np

from rca_analysis.tool_lab.tests import Skip, require


def _hyp():
    require("hypothesis")
    from hypothesis import given, settings, strategies as st
    return given, settings, st


def test_wp02_replay_is_causal():
    given, settings, st = _hyp()
    from wp02.features import replay

    @settings(max_examples=80, deadline=None)
    @given(st.integers(2, 15), st.integers(0, 14), st.integers(0, 10_000))
    def prop(n, i, seed):
        i = min(i, n - 1)
        rng = np.random.default_rng(seed)
        ops = np.cumsum(rng.integers(1, 3, n))
        a = rng.normal(size=(n, 3, 8))
        a[rng.random(a.shape) < .1] = np.nan
        j = rng.normal(size=(n, 12))
        fb = rng.normal(size=(3, 8))
        v0, m0 = replay(ops, a, j, fb)
        a2, j2 = a.copy(), j.copy()
        a2[i + 1:] = rng.normal(size=a2[i + 1:].shape)
        j2[i + 1:] = rng.normal(size=j2[i + 1:].shape)
        late = (ops > 4) & (np.arange(n) < i)  # earlier readings outside the reference window
        a2[late] = rng.normal(size=a2[late].shape)
        v1, m1 = replay(ops, a2, j2, fb)
        assert np.allclose(v0[i], v1[i], equal_nan=True) and np.array_equal(m0[i], m1[i])

    prop()


def test_wp02_fallback_reference_ignores_late_operations_and_tool_order():
    given, settings, st = _hyp()
    from wp02.features import fallback_reference

    @settings(max_examples=40, deadline=None)
    @given(st.integers(2, 6), st.integers(0, 10_000))
    def prop(k, seed):
        rng = np.random.default_rng(seed)
        tools = []
        for _ in range(k):
            n = int(rng.integers(5, 12))
            tools.append(SimpleNamespace(operation=np.arange(1, n + 1), absolute=rng.normal(size=(n, 3, 8))))
        ref = fallback_reference(tools)
        for t in tools:
            t.absolute[t.operation > 4] = rng.normal(size=t.absolute[t.operation > 4].shape) * 100
        assert np.allclose(ref, fallback_reference(tools[::-1]))

    prop()


def test_wp01_splits_never_put_a_tool_on_two_sides():
    given, settings, st = _hyp()
    from wp01.splits import partitions, splits

    @settings(max_examples=60, deadline=None)
    @given(st.sets(st.text("ABCDEFGHT0123456789", min_size=1, max_size=4), min_size=10, max_size=20),
           st.text(max_size=6))
    def prop(tools, name):
        tools = sorted(tools)
        parts = partitions(tools, 5, name)
        assert sorted(sum(parts, [])) == tools
        for f in splits(name, tools):
            assert not set(f["train"]) & set(f["test"]) and sorted(f["train"] + f["test"]) == tools
            for rot in f["inner"]:
                assert not set(rot["train"]) & set(rot["validation"])
                assert sorted(rot["train"] + rot["validation"]) == f["train"]
                assert not set(rot["validation"]) & set(f["test"])

    prop()


def test_wp03_first_passage_survival_is_monotone_and_finite():
    given, settings, st = _hyp()
    torch = require("torch")
    from wp03.passage import first_passage

    @settings(max_examples=30, deadline=None)
    @given(st.integers(2, 5), st.integers(0, 10_000))
    def prop(s, seed):
        g = torch.Generator().manual_seed(seed)
        rates = torch.rand(s, generator=g, dtype=torch.float64) * 2 + .05
        q = torch.zeros(s + 1, s + 1, dtype=torch.float64)
        for i in range(s):  # forward-only stages, absorbing failure
            q[i, i + 1] = rates[i]
            q[i, i] = -rates[i]
        pi = torch.softmax(torch.rand(s, generator=g, dtype=torch.float64), 0)
        prev = 1.0
        for h in (0.0, 50.0, 200.0, 800.0, 3200.0):
            f = first_passage(pi, q, h)
            surv = float(f.survival)
            assert np.isfinite(surv) and -1e-12 <= surv <= prev + 1e-12
            prev = surv

    prop()


def test_wp09_prefix_reference_ignores_late_and_current_readings():
    given, settings, st = _hyp()
    require("torch")
    try:
        from wp09.reference import Q, prefix_reference
        from wp05.batch import SHAPES
    except ImportError as e:
        raise Skip(f"wp09.reference import failed: {e}") from e

    def reading(k, rng):
        s = SHAPES[k]
        payload = dict(x=rng.normal(size=s).astype(np.float32), mask=np.ones(s[:-1], bool))
        if k == "F":
            payload["axes"] = np.ones(3, bool)
        return SimpleNamespace(payload=payload)

    @settings(max_examples=20, deadline=None)
    @given(st.integers(3, 9), st.integers(0, 10_000))
    def prop(n, seed):
        rng = np.random.default_rng(seed)
        ops = np.cumsum(rng.integers(1, 3, n))
        trace = [SimpleNamespace(op=int(o), readings={k: reading(k, rng) for k in "FIT" if rng.random() < .8})
                 for o in ops]
        a = prefix_reference([trace])
        i = int(rng.integers(0, n))
        changed = [SimpleNamespace(op=p.op, readings=dict(p.readings)) for p in trace]
        for j, p in enumerate(changed):
            if j >= i or p.op > Q:  # the current event, the future, and anything after operation Q
                p.readings = {k: reading(k, rng) for k in p.readings}
        b = prefix_reference([changed])
        for k in "FIT":
            assert np.allclose(a["x"][k][0, i], b["x"][k][0, i]) and np.array_equal(a["mask"][k][0, i],
                                                                                     b["mask"][k][0, i])
        assert np.array_equal(a["status"][0, i], b["status"][0, i])

    prop()
