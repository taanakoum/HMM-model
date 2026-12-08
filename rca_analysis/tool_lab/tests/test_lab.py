"""Correctness of the lab's own code on synthetic data (no real data, no labels)."""

import numpy as np

from rca_analysis.tool_lab import common, conformal, coral, descriptors, harness as H, hierarchy, shift
from rca_analysis.tool_lab.tests import require

RNG = np.random.default_rng(0)


# ----------------------------------------------------------------------------- synthetic tools
def synthetic_tool(u, n=14, seed=0, shift_=0.0):
    rng = np.random.default_rng(seed)
    life = rng.uniform(800, 1600)
    tau = np.cumsum(rng.uniform(40, 80, n))
    ops = np.arange(1, n + 1)
    wear = tau / life
    absolute = (rng.normal(0, .3, (n, 3, 8)) + wear[:, None, None] + shift_)
    absolute[rng.random((n, 3, 8)) < .05] = np.nan
    joint = rng.normal(0, .3, (n, 12)) + wear[:, None]
    ctx = np.array([np.nan, np.nan, np.nan, 0., 0., 1.])
    d = common.ToolData(tool=u, ids=np.array([f"{u}/{i}" for i in range(n)]), operation=ops, tau=tau, context=ctx,
                        absolute=absolute, joint=joint, catch=rng.normal(size=(n, 3, 24)),
                        spectral=rng.random((n, 3, 3)), cross=rng.normal(size=(n, 18)),
                        window=rng.normal(size=(n, 3, common.WINDOW)), force=np.ones(n, bool))
    rul = np.maximum(life - tau, 1)
    return d, {d.ids[i]: float(rul[i]) for i in range(n) if i % 2 == 0 or i > 3}


def toolset(k=6):
    data, labels = {}, {}
    for j in range(k):
        d, lab = synthetic_tool(f"T{j}", seed=j)
        data[d.tool], labels[d.tool] = d, lab
    return data, labels


def as_series(d):
    from wp02.data import Series
    n = len(d.ids)
    return Series(ids=d.ids, operation=d.operation, tau=d.tau, absolute=d.absolute, joint=d.joint,
                  image=np.full((n, 19), np.nan), force_hash=np.array(["h"] * n), image_hash=np.array([""] * n),
                  image_new_operation=np.full(n, -1), context=d.context)


# ----------------------------------------------------------------------------- estimator
def test_ridge_reproduces_wp02_fit_probe_usage_rel():
    from wp02.probes import fit_probe
    data, labels = toolset()
    units = sorted(data)
    ref = fit_probe({u: as_series(data[u]) for u in units}, labels, "usage_rel", 0.1)
    ctx = H.context(data, H.ARMS["P"])
    ours = H.fit_arm(data, labels, units, "P", 0.1, ctx)
    for u in units:
        a = ref.predict(as_series(data[u]))
        b = ours.predict(*H.design(data[u], "P", ctx))
        assert np.allclose(a, b, atol=1e-10), (u, np.abs(a - b).max())


def test_dual_solution_equals_primal():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 50))
    targets = [rng.uniform(100, 900, 8), rng.uniform(100, 900, 12)]
    coef, b = H.solve_weighted(X, targets, 0.3)  # p > n -> dual
    w = np.r_[np.full(8, 1 / 16), np.full(12, 1 / 24)]
    y = np.concatenate(targets) / 100
    xbar, ybar = w @ X, w @ y
    Xc = X - xbar
    primal = np.linalg.solve(Xc.T @ (w[:, None] * Xc) + .3 * np.eye(50), Xc.T @ (w * (y - ybar)))
    assert np.allclose(coef, primal, atol=1e-9) and np.isclose(b, ybar - xbar @ primal)


def test_prefix_relative_matches_wp02_replay():
    from wp02.features import replay
    rng = np.random.default_rng(2)
    n = 10
    ops = np.arange(1, n + 1)
    absolute = rng.normal(size=(n, 3, 8))
    fb = rng.normal(size=(3, 8))
    ref, _ = replay(ops, absolute, rng.normal(size=(n, 12)), fb)
    ours = H.prefix_relative(ops, absolute.reshape(n, 24), fb.reshape(24))
    for c in range(3):
        assert np.allclose(ref[:, 16 * c + 8:16 * c + 16], ours[:, 24 + 8 * c:24 + 8 * c + 8])


def test_balanced_median_matches_wp02_fallback_and_ignores_late_ops():
    from wp02.features import fallback_reference
    data, _ = toolset()
    ref = fallback_reference(list(data.values()))
    ours = H.balanced_median([d.absolute.reshape(len(d.ids), 24)[d.operation <= 4] for d in data.values()])
    assert np.allclose(ref.reshape(24), ours, equal_nan=True)


def test_prefix_relative_is_causal():
    hyp = require("hypothesis")
    from hypothesis import given, settings, strategies as st

    @settings(max_examples=60, deadline=None)
    @given(st.integers(4, 12), st.integers(0, 11), st.integers(0, 10_000))
    def prop(n, i, seed):
        i = min(i, n - 1)
        rng = np.random.default_rng(seed)
        ops = np.cumsum(rng.integers(1, 3, n))
        v = rng.normal(size=(n, 5))
        fb = rng.normal(size=5)
        a = H.prefix_relative(ops, v, fb)
        w = v.copy()
        w[i + 1:] = rng.normal(size=w[i + 1:].shape)  # change the future
        late = (ops > H.Q) & (np.arange(n) < i)
        w[late] = rng.normal(size=w[late].shape)  # change earlier readings that are past the reference window
        b = H.prefix_relative(ops, w, fb)
        assert np.allclose(a[i], b[i])
    del hyp
    prop()


def test_audit_rejects_overlap():
    a = H.Audit()
    a.log(fit_scope=["T1"], query_scope=["T2"])
    try:
        a.log(fit_scope=["T1", "T2"], query_scope=["T2"])
    except AssertionError:
        return
    raise AssertionError("overlap not caught")


def test_run_arm_scopes_on_synthetic_rotations():
    data, labels = toolset(8)
    tools = sorted(data)
    fold = dict(train=tools, inner=[dict(train=[t for t in tools if t not in v], validation=v)
                                    for v in (tools[0:2], tools[2:4], tools[4:6], tools[6:8])])
    audit = H.Audit()
    rows_c = H.run_arm("syn", data, labels, fold, "constant", audit)
    rows_p = H.run_arm("syn", data, labels, fold, "P", audit)
    assert sorted(H.per_tool(rows_p)) == tools
    assert all(not set(f["ctx_scope"]) & set(f["query_scope"]) for f in audit.fits)
    assert H.equal_tool(rows_p) < H.equal_tool(rows_c)  # wear is in the features by construction
    d = H.paired_delta(rows_p, rows_c)
    assert d["lo"] <= d["delta"] <= d["hi"]


# ----------------------------------------------------------------------------- descriptors
def test_descriptors_unknown_stays_unknown():
    require("pycatch22")
    fs = 1000.
    t = np.arange(8192) / fs
    x = np.c_[np.sin(2 * np.pi * 100 * t), np.full(8192, 3.0), np.full(8192, np.nan)]
    c = descriptors.catch24(x)
    assert np.isfinite(c[0]).sum() >= 20 and np.isnan(c[1]).all() and np.isnan(c[2]).all()
    short = descriptors.catch24(x[:20])
    assert np.isnan(short).all()
    assert np.isnan(descriptors.cross_axis(x, t, fs)[[5, 10]]).all()  # pairs with the dead axis


def test_spectral_and_cross_axis_on_known_signals():
    from scipy.signal import butter, sosfiltfilt
    fs = 1000.
    t = np.arange(8192) / fs
    rng = np.random.default_rng(3)
    tone = np.sin(2 * np.pi * 100 * t)
    s = descriptors.spectral(np.c_[tone, tone, tone], t, fs)
    assert abs(s[0, 0] - .2) < .02 and abs(s[0, 2] - .2) < .02  # 100 Hz = 0.2 of 500 Hz
    shared = sosfiltfilt(butter(4, 40, fs=fs, output="sos"), rng.normal(size=t.size + 20))
    a = shared[20:] + .05 * rng.normal(size=t.size)
    b = shared[10:-10] + .05 * rng.normal(size=t.size)  # Fy = Fx delayed by 10 ms, independent noise
    c = descriptors.cross_axis(np.c_[a, b, rng.normal(size=t.size)], t, fs)
    assert c[0] > .9 and abs(abs(c[1]) - .010) < 1e-3  # peak correlation at the 10 ms lag
    assert c[2] > .8 and c[4] < .3  # coherent below 40 Hz, not in 150-500 Hz
    assert c[5] < .2  # Fx vs independent Fz: no correlation
    assert np.all(np.abs(c[[0, 5, 10]]) <= 1 + 1e-9)


def test_block_window():
    t = np.arange(8192) / 1000.
    x = np.c_[np.full(8192, 2.0), np.arange(8192.), np.full(8192, np.nan)]
    w = common.block_window(x, t)
    assert w.shape == (3, common.WINDOW) and np.allclose(w[0], 2) and np.isnan(w[2]).all()
    assert np.all(np.diff(w[1]) > 0)


# ----------------------------------------------------------------------------- shift / CORAL / conformal / hierarchy
def test_mmd_power_and_size():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(60, 5))
    _, p = shift.mmd_test(X, rng.normal(size=(20, 5)) + 1.0, perms=200)
    assert p < .01
    rejections = sum(shift.mmd_test(rng.normal(size=(40, 5)), rng.normal(size=(15, 5)), perms=100, seed=s)[1] < .05
                     for s in range(40))
    assert rejections <= 6  # nominal 5 % of 40 = 2


def test_coral_matches_target_covariance():
    rng = np.random.default_rng(5)
    Xs = rng.normal(size=(4000, 3)) @ np.array([[2, 0, 0], [.5, 1, 0], [0, .3, .5]])
    Xt = rng.normal(size=(4000, 3)) @ np.array([[1, 0, 0], [0, 3, 0], [.2, 0, 1]])
    A = coral.coral_matrix(Xs, Xt, 0.0)
    assert np.allclose(np.cov(Xs @ A, rowvar=False), np.cov(Xt, rowvar=False), atol=1e-6)


def test_coral_matches_skada():
    require("skada")
    from skada import CORALAdapter
    rng = np.random.default_rng(6)
    Xs = rng.normal(size=(300, 4)) @ rng.normal(size=(4, 4))
    Xt = rng.normal(size=(200, 4)) @ rng.normal(size=(4, 4))
    X = np.vstack((Xs, Xt))
    dom = np.r_[np.ones(len(Xs)), -np.ones(len(Xt))].astype(int)
    ad = CORALAdapter(reg=0.5).fit(X, sample_domain=dom)
    theirs = ad.transform(X, sample_domain=dom, allow_source=True)[:len(Xs)]
    ours = (Xs - Xs.mean(0)) @ coral.coral_matrix(Xs, Xt, 0.5)
    assert np.allclose(ours, theirs, atol=1e-6), np.abs(ours - theirs).max()


def test_conformal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(7)
    hits = []
    for _ in range(400):
        s = np.abs(rng.normal(size=60))
        q = conformal.conformal_quantile(s[:50], .1)
        hits.append(np.mean(s[50:] <= q))
    assert .88 <= np.mean(hits) <= .95
    assert conformal.conformal_quantile([1.0, 2.0], .1) == float("inf")


def test_conformal_matches_crepes():
    require("crepes")
    # crepes indexes int((1 - confidence) * (n + 1)) - 1 on descending scores; in floats 1 - 0.9 =
    # 0.0999..98, so when (n + 1) * alpha is an integer crepes takes one rank more (conservative).
    # Everywhere else the two must agree exactly; at those n they must differ by exactly one rank.
    rng = np.random.default_rng(8)
    for sizes in ((97, 104, 98), (99, 100, 101), (40, 59, 150)):
        bins = np.repeat(np.arange(3), sizes)
        scores = np.abs(rng.normal(size=len(bins)))
        test_bins = np.arange(3)
        ours, theirs = conformal.crepes_check(scores, bins, np.zeros(3), test_bins)
        for b, n in enumerate(sizes):
            s = np.sort(scores[bins == b])
            if abs((n + 1) * .1 - round((n + 1) * .1)) > 1e-9:
                assert np.isclose(ours[b], theirs[b], atol=1e-12), (n, ours[b], theirs[b])
            else:
                k = int(np.searchsorted(s, ours[b]))
                assert np.isclose(theirs[b], s[k + 1], atol=1e-12), (n, ours[b], theirs[b])


def test_hierarchy_recovers_variances_and_pooling_helps():
    require("statsmodels")
    rng = np.random.default_rng(9)
    X, y, g = [], [], []
    for u in range(30):
        b = rng.normal(0, 1.0)
        x = rng.normal(size=(20, 2))
        X.append(x)
        y.append(1 + x @ [.5, -.3] + b + rng.normal(0, .2, 20))
        g += [u] * 20
    m = hierarchy.reml(np.vstack(X), np.concatenate(y), np.asarray(g))
    assert .6 < m["sigma_b"] < 1.5 and .15 < m["sigma_e"] < .25


def test_offset_model_recovers_signal_and_stays_flat_on_noise():
    from rca_analysis.tool_lab import offset
    rng = np.random.default_rng(10)
    F = rng.normal(size=(40, 3))
    F[rng.random(F.shape) < .05] = np.nan
    b = .5 * np.nan_to_num(F[:, 0]) + .05 * rng.normal(size=40)
    f = offset.fit_offset_model(F, b, penalty=.01)
    Fn = rng.normal(size=(200, 3))
    assert np.corrcoef(f(Fn), .5 * Fn[:, 0])[0, 1] > .95
    noise = offset.fit_offset_model(F, rng.normal(size=40), penalty=1.0)
    assert np.std(noise(Fn)) < .3  # heavy penalty on pure noise: near the mean


def test_offset_decomposition_recovers_sigmas():
    from rca_analysis.tool_lab import offset
    rng = np.random.default_rng(11)
    resid = [rng.normal(rng.normal(0, .6), .3, int(rng.integers(20, 40))) for _ in range(400)]
    sb, se = offset.decompose(resid)
    assert abs(sb - .6) < .06 and abs(se - .3) < .02


def test_early_features_ignore_everything_after_operation_4():
    from rca_analysis.tool_lab import offset
    d, _ = synthetic_tool("T0", n=12, seed=3)
    a = offset.early_features(d)
    late = d.operation > 4
    absolute = d.absolute.copy()
    absolute[late] = 99.0
    tau = d.tau.copy()
    tau[late] += 1e4
    b = offset.early_features(common.ToolData(**{**d.__dict__, "absolute": absolute, "tau": tau}))
    assert all(np.allclose(a[k], b[k], equal_nan=True) for k in a)


def test_wear_crossing_and_threshold_labels():
    from rca_analysis.tool_lab import labels_alt
    tau = np.array([100., 200., 300., 400.])
    fit = labels_alt.isotonic(tau, np.array([20., 50., 40., 90.]))  # non-monotone reading is pooled
    assert np.all(np.diff(fit) >= 0)
    assert np.isclose(labels_alt.crossing(tau, np.array([20., 45., 45., 90.]), 60.), 300 + 15 / 45 * 100)
    assert labels_alt.crossing(tau, fit, 500.) is None  # never reached -> censored
    d, _ = synthetic_tool("T0", n=6, seed=1)
    lab, ends = labels_alt.threshold_labels({"T0": d}, {"T0": (d.tau, np.linspace(0, 100, 6))}, 50.)
    assert all(y > 0 and np.isclose(y + d.tau[list(d.ids).index(e)], ends["T0"]) for e, y in lab["T0"].items())


def test_pooled_probe_scopes_and_shapes():
    from rca_analysis.tool_lab import pooled
    data, labels, folds = {}, {}, {}
    for ds in pooled.DATASETS:
        data[ds], labels[ds], folds[ds] = synthetic_fold()
    audit = H.Audit()
    rows = pooled.run(data, labels, folds, audit)
    for ds in pooled.DATASETS:
        assert sorted(r["tool"] for r in rows[ds]) == sorted(folds[ds]["train"])
    assert all(not set(f["ctx_scope"]) & set(f["query_scope"]) for f in audit.fits)


def synthetic_fold(k=8):
    data, labels = {}, {}
    for j in range(k):  # unequal lengths, as on real data
        d, lab = synthetic_tool(f"T{j}", n=10 + 3 * j, seed=j)
        data[d.tool], labels[d.tool] = d, lab
    tools = sorted(data)
    fold = dict(train=tools, inner=[dict(train=[t for t in tools if t not in tools[i:i + 2]],
                                         validation=tools[i:i + 2]) for i in range(0, k, 2)])
    return data, labels, fold


def test_end_to_end_diagnostics_on_synthetic_fold():
    require("statsmodels")
    data, labels, fold = synthetic_fold()
    audit = H.Audit()
    p_rows = H.run_arm("syn", data, labels, fold, "P", audit)
    h = hierarchy.run("syn", data, labels, fold)
    assert h["variance"]["sigma_e"] > 0 and len(h["rows"]) == len(fold["train"])
    s = shift.shift_table("syn", data, fold, p_rows, perms=50)
    assert s["n"] == len(fold["train"])
    c = coral.run("syn", data, labels, fold, p_rows, audit=audit)
    k = conformal.run("syn", data, labels, fold, p_rows, audit=audit)
    assert len(c) == len(k) == len(fold["train"])
    assert all(0 <= r["cover_pooled"] <= 1 and np.isfinite(r["mae_coral"]) for r, rr in zip(k, c) for r in [r | rr])
    from rca_analysis.tool_lab import offset
    o = offset.run("syn", data, labels, fold, p_rows, audit=audit)
    s = offset.summarise(o)
    assert len(o) == len(fold["train"]) and np.isfinite(list(s["equal_tool"].values())).all()
    assert all(np.isclose(r["mae_P"], rp["mae"]) for r, rp in zip(o, p_rows))  # control = the P arm itself
    o2 = offset.run("syn", data, labels, fold, p_rows, scale="seconds")
    for r, rp in zip(o2, p_rows):
        assert np.isclose(r["mae_P"], rp["mae"])
        y, pred = np.array(rp["true"]), np.array(rp["pred"])
        late = np.array(rp["op"]) > offset.Q
        b = np.mean(y - pred)  # additive oracle: same offset, applied after operation 4, clipped at 0
        assert np.isclose(r["mae_oracle"], np.mean(abs(np.where(late, np.maximum(pred + b, 0), pred) - y)))
    assert all(not set(f["ctx_scope"]) & set(f["query_scope"]) for f in audit.fits)
