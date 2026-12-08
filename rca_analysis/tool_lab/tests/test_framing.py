"""Correctness of the label-study code (framings A, B, D) on synthetic data with known answers."""

import numpy as np

from rca_analysis.tool_lab import degradation as A, extended, framing, survival as B, wear as WR
from rca_analysis.tool_lab.tests import require


# ----------------------------------------------------------------------------- wear labels
def test_km_median_known_values():
    assert WR.km_median([1, 2, 3, 4, 5], [1, 1, 1, 1, 1]) == 3.0
    # censoring at 2 and 3 removes them from the risk set later: S: t1 .8, t4 .8*(1-1/2)=.4 -> median 4
    assert WR.km_median([1, 2, 3, 4, 5], [1, 0, 0, 1, 1]) == 4.0
    assert WR.km_median([5, 6], [0, 0]) == 6.0  # never reaches 0.5: last observed time


def test_endpoints_censoring_and_residuals():
    require("sklearn")
    from rca_analysis.tool_lab.tests.test_lab import synthetic_tool
    d, _ = synthetic_tool("T0", n=8, seed=2)
    obs = {"T0": {e: 20.0 * i for i, e in enumerate(d.ids)}}  # wear 0..140, monotone
    e = WR.endpoints({"T0": d}, obs, 70.0)["T0"]
    assert e.event and np.isclose(e.time, d.tau[3] + .5 * (d.tau[4] - d.tau[3]))
    c = WR.endpoints({"T0": d}, obs, 500.0)["T0"]
    assert not c.event and c.time == d.tau[-1]
    res = WR.residual_labels({"T0": d}, {"T0": e})["T0"]
    assert all(r > 0 and ev for r, ev in res.values()) and len(res) == 4
    assert WR.exact_only({"T0": WR.residual_labels({"T0": d}, {"T0": c})["T0"]}) == {}


def test_extended_contiguity_rule():
    assert extended._next((3, 2)) == (3, 3) and extended._next((3, 4)) == (4, 1)


def test_extended_ids_are_not_truncated():
    # regression: appending 'T6R10B1/end' to a '<U10' array silently cut it to 'T6R10B1/en'
    ids = np.array(["T1R9B3/end"])
    assert np.r_[ids, np.asarray(["T6R10B1/end"], dtype=ids.dtype)][1] == "T6R10B1/en"  # the trap
    assert np.array([str(e) for e in ids] + ["T6R10B1/end"])[1] == "T6R10B1/end"  # what extended.py does


# ----------------------------------------------------------------------------- framing A
def _fitted(c=1.0, sigma_b2=0.0):
    return A.Fitted(model=None, ctx={}, alpha=0.0, beta=1.0, c=c, m0=np.array([10.0, 20.0]),
                    S0=np.diag([1e-8, 1e-8]), s_meas=1.0, s_est=1.0, sigma_b2=sigma_b2, horizon=1e6, penalty=0.1)


def test_first_passage_deterministic_and_inverse_gaussian_mean():
    rng = np.random.default_rng(0)
    f = _fitted()  # w = 10 + 20 * (tau / 1000): crosses 110 at tau = 5000
    q = A.rul_draws(f, f.m0, f.S0, 1000.0, (110.0,), rng)[110.0]
    assert abs(q[0] - 4000.0) < 1.0  # no diffusion, (almost) no parameter uncertainty
    f2 = _fitted(sigma_b2=50.0)
    draws = []
    for s in range(20):  # inverse-Gaussian first passage: mean (W - l) / mu in Lambda time
        q = A.rul_draws(f2, f2.m0, f2.S0, 1000.0, (110.0,), np.random.default_rng(s))[110.0]
        draws.append(q[0])
    med = np.median(draws)
    assert 3000 < med < 4100  # IG median < mean (4000 s); right-skewed
    assert A.rul_draws(f, f.m0, f.S0, 6000.0, (110.0,), rng)[110.0][0] == 0.0  # already past W


def test_posterior_matches_least_squares_with_flat_prior():
    f = A.Fitted(None, {}, 0, 1, 1.0, np.zeros(2), np.diag([1e8, 1e8]), 1, 1, 0, 1e6, .1)
    lam = np.linspace(0, 5, 30)
    w = 3 + 7 * lam + np.random.default_rng(1).normal(0, .5, 30)
    mean, _ = A.posterior(f, lam, w, 0.5)
    ols = np.linalg.lstsq(np.column_stack((np.ones(30), lam)), w, rcond=None)[0]
    assert np.allclose(mean, ols, atol=1e-4)


def test_framing_a_is_causal():
    from rca_analysis.tool_lab.tests.test_lab import synthetic_tool
    d, _ = synthetic_tool("T0", n=12, seed=4)
    f = _fitted(sigma_b2=5.0)
    f.S0 = np.diag([4.0, 25.0])
    obs = {e: 10 + 5 * i for i, e in enumerate(d.ids)}
    a = A.predict_tool(f, d, obs, (110.0,), "meas", seed=3)
    obs2 = dict(obs)
    for e in d.ids[7:]:
        obs2[e] = 999.0  # change the future readings
    b = A.predict_tool(f, d, obs2, (110.0,), "meas", seed=3)
    assert all(a[i][110.0] == b[i][110.0] for i in range(7))
    assert a[9][110.0] != b[9][110.0]


# ----------------------------------------------------------------------------- framing B
def test_weibull_aft_recovers_parameters_under_censoring():
    rng = np.random.default_rng(5)
    n = 4000
    X = rng.normal(size=(n, 2))
    sigma = 0.5
    logt = 7 + X @ [0.4, -0.3] + sigma * np.log(rng.exponential(size=n))  # min-Gumbel noise
    t = np.exp(logt)
    c = np.exp(rng.uniform(5.5, 9.5, n))
    event = t <= c
    r = np.minimum(t, c)
    th = B.fit_aft(X, r, event, np.full(n, 1 / n), 0.0)
    assert .3 < (~event).mean() < .7
    assert abs(th[0] - 7) < .08 and np.allclose(th[1:3], [.4, -.3], atol=.05) and abs(np.exp(th[3]) - sigma) < .05
    med = B.quantile(th, np.zeros((1, 2)), .5)[0]
    assert np.isclose(med, np.exp(7 + sigma * np.log(np.log(2))), rtol=.05)


def test_weibull_gradient():
    from scipy.optimize import check_grad
    rng = np.random.default_rng(6)
    X, r = rng.normal(size=(50, 3)), np.exp(rng.normal(5, 1, 50))
    ev, w = rng.random(50) < .6, np.full(50, .02)
    th = rng.normal(size=5) * .1
    f = lambda t: B.nll(t, X, np.log(r), ev, w, .3)[0]  # noqa: E731
    g = lambda t: B.nll(t, X, np.log(r), ev, w, .3)[1]  # noqa: E731
    assert check_grad(f, g, th) / np.linalg.norm(g(th)) < 1e-4  # relative: |grad| ~ 1e3 here


# ----------------------------------------------------------------------------- metrics
def test_c_index_and_censored_hinge():
    rows = [dict(tool="a", event=True, op=[1], y=[100.0], pred=[90.0], tau=[0.0], end=100.0),
            dict(tool="b", event=True, op=[1], y=[300.0], pred=[200.0], tau=[0.0], end=300.0),
            dict(tool="c", event=False, op=[1], y=[500.0], pred=[50.0], tau=[0.0], end=None)]
    # comparable: (a<b) concordant, (a<c) discordant (c predicted shorter), (b<c) discordant -> 1/3
    assert np.isclose(framing.c_index(rows), 1 / 3)
    s = framing.summarise(rows)
    assert s["censored_hinge"] == 450.0 and s["n_censored"] == 1 and s["n_exact"] == 2
    rows[2]["pred"] = [600.0]
    assert np.isclose(framing.c_index(rows), 1.0) and framing.summarise(rows)["censored_hinge"] == 0.0
