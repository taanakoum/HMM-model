"""D06: causal continuous-time HMM on the cross-fitted wear readings (spec section 7.3).

States k = 1..K ordered, forward-only: Q_{k,k+1} = softplus(a_k) per ks, Q_kk = -sum, last state absorbing,
P_i = exp(Q dtau_i / 1000) (identity at zero gap). Emission of a reading W_hat with readout sd: Student-t (nu 4) with
location m_k (ordered by cumulative softplus increments) and scale sqrt(s_k^2 + sd^2) (the readout's predicted
uncertainty enters the emission variance). Missing reading = unit emission. Forward filter only (no smoothing):
  pi_i^- = pi_{i-1} P_i,  Z_i = pi_i^- e_i,  pi_i = (pi_i^- * e_i) / Z_i.
Loss L_H = -mean log Z + lambda_a KL(q_anchor || pi) (soft wear bands from TRAINING wear, fit tools only),
lambda_a = 0.1. 'fixed' variant: discrete-time P independent of the gap (the fixed-transition control).
Initial rates: fleet wear rate / band width. Several initialisations; the best by MONITOR-tool predictive
log-likelihood (label-free) is kept.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

NU = 4.0


def _t_logpdf(x, loc, scale):
    z = (x - loc) / scale
    return (math.lgamma((NU + 1) / 2) - math.lgamma(NU / 2) - 0.5 * math.log(NU * math.pi)
            - torch.log(scale) - (NU + 1) / 2 * torch.log1p(z * z / NU))


def _isp(x):
    return float(np.log(np.expm1(max(x, 1e-6))))


class CTHMM(nn.Module):
    def __init__(self, K, edges, rate_ks, fixed=False, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.K, self.fixed = K, fixed
        width = max(np.diff(edges).mean(), 5.0)
        mids = np.r_[edges[0] - width / 2, (edges[:-1] + edges[1:]) / 2, edges[-1] + width / 2][:K]
        jitter = lambda n: 0.1 * torch.randn(n, generator=g, dtype=torch.float64)  # noqa: E731
        self.m0 = nn.Parameter(torch.tensor(float(mids[0]), dtype=torch.float64))
        self.dm = nn.Parameter(torch.tensor([_isp(d) for d in np.diff(mids)], dtype=torch.float64) + jitter(K - 1))
        self.ls = nn.Parameter(torch.full((K,), math.log(10.0), dtype=torch.float64) + jitter(K))
        q0 = rate_ks / width  # transitions per ks
        self.a = nn.Parameter(torch.full((K - 1,), _isp(q0), dtype=torch.float64) + jitter(K - 1))
        self.p0 = nn.Parameter(torch.tensor([2.0] + [-2.0] * (K - 1), dtype=torch.float64))

    def locs(self):
        return torch.cat([self.m0.view(1), self.m0 + torch.cumsum(F.softplus(self.dm), 0)])

    def Q(self):
        q = F.softplus(self.a) + 1e-6
        Q = torch.zeros(self.K, self.K, dtype=torch.float64)
        idx = torch.arange(self.K - 1)
        Q[idx, idx + 1] = q
        Q[idx, idx] = -q
        return Q

    def P(self, dtau_s):
        dt = 1.0 if self.fixed else dtau_s / 1000.0
        if dt <= 0:
            return torch.eye(self.K, dtype=torch.float64)
        return torch.matrix_exp(self.Q() * dt)

    def filter(self, obs, query_taus=None, query_after=None):
        """obs: list of dicts (tau, W, sd, i, order) in causal order. Returns (sum log Z, n, filtered pis per obs,
        pis at queries). query_after: list of (i, tau_q): the query of pass i sees obs with i' < i or (i'=i, order 0)."""
        pi = F.softmax(self.p0, 0)
        t_prev, logZ, pis = 0.0, [], []
        loc = self.locs()
        sc0 = torch.exp(self.ls)
        q_out = []
        qi = 0
        queries = query_after or []
        seq = sorted(obs, key=lambda o: (o["i"], o["order"]))
        j = 0
        while True:
            # answer queries whose visibility boundary is reached
            while qi < len(queries):
                iq, tq = queries[qi]
                if j < len(seq) and (seq[j]["i"] < iq or (seq[j]["i"] == iq and seq[j]["order"] == 0)):
                    break
                q_out.append(pi @ self.P(tq - t_prev) if tq >= t_prev else pi)
                qi += 1
            if j >= len(seq):
                break
            o = seq[j]
            pi = pi @ self.P(o["tau"] - t_prev)
            t_prev = max(t_prev, o["tau"])
            sc = torch.sqrt(sc0 ** 2 + o["sd"] ** 2)
            le = _t_logpdf(torch.tensor(o["W"], dtype=torch.float64), loc, sc)
            lz = torch.logsumexp(torch.log(pi + 1e-300) + le, 0)
            pi = torch.exp(torch.log(pi + 1e-300) + le - lz)
            logZ.append(lz)
            pis.append(pi)
            j += 1
        tot = torch.stack(logZ).sum() if logZ else torch.tensor(0.0, dtype=torch.float64)
        return tot, len(logZ), pis, q_out


def bands(train_wear, K):
    w = np.concatenate([x[np.isfinite(x)] for x in train_wear])
    return np.quantile(w, np.linspace(0, 1, K + 1)[1:-1])


def soft_band(w, edges, temp=5.0):
    """Soft band membership of a true training wear value (logistic at each edge)."""
    c = 1 / (1 + np.exp(-(w - edges) / temp))  # P(beyond edge k)
    p = np.r_[1 - c[0], c[:-1] - c[1:], c[-1]] if len(edges) > 1 else np.r_[1 - c[0], c[0]]
    return np.clip(p, 1e-4, 1)


def fit(streams_fit, wear_fit, streams_mon, K=3, fixed=False, inits=3, steps=150, lam_a=0.1, seed=0, rate_ks=None):
    """streams_fit: {tool: obs}; wear_fit: {tool: true training wear by pass index} (anchors only).
    Returns the model with the best monitor predictive log-likelihood (label-free), and diagnostics."""
    edges = bands(list(wear_fit.values()), K)
    if rate_ks is None:
        rate_ks = 20.0
    best, diag = None, []
    for s in range(inits):
        torch.manual_seed(seed * 100 + s)
        mdl = CTHMM(K, edges, rate_ks, fixed, seed * 100 + s)
        opt = torch.optim.Adam(mdl.parameters(), lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            loss = 0.0
            for u, obs in streams_fit.items():
                tot, n, pis, _ = mdl.filter(obs)
                if n == 0:
                    continue
                kl = 0.0
                cnt = 0
                for o, pi in zip(sorted(obs, key=lambda q: (q["i"], q["order"])), pis):
                    w = wear_fit[u][o["i"]]
                    if np.isfinite(w):
                        qa = torch.tensor(soft_band(w, edges), dtype=torch.float64)
                        qa = qa / qa.sum()
                        kl = kl + torch.sum(qa * (torch.log(qa) - torch.log(pi + 1e-12)))
                        cnt += 1
                loss = loss + (-tot / n) + lam_a * (kl / max(cnt, 1))
            (loss / len(streams_fit)).backward()
            opt.step()
        with torch.no_grad():
            tot_m, n_m, _, _ = mdl.filter(streams_mon)
            score = float(tot_m / max(n_m, 1))
            occ = []
            for obs in streams_fit.values():
                _, _, pis, _ = mdl.filter(obs)
                occ += [p.numpy() for p in pis]
            occ = np.mean(occ, 0)
        diag.append(dict(init=s, monitor_loglik=score, occupancy=occ.tolist(),
                         locs=mdl.locs().detach().numpy().tolist(), rates=(F.softplus(mdl.a) + 1e-6).detach().numpy().tolist()))
        if best is None or score > best[0]:
            best = (score, mdl)
    entropy = float(-np.sum(np.array(diag[[d["monitor_loglik"] for d in diag].index(best[0])]["occupancy"]) *
                            np.log(np.array(diag[[d["monitor_loglik"] for d in diag].index(best[0])]["occupancy"]) + 1e-12)))
    return best[1], dict(inits=diag, edges=edges.tolist(), occupancy_entropy=entropy)


def query_pis(mdl, obs, queries):
    with torch.no_grad():
        tot, n, _, q = mdl.filter(obs, query_after=queries)
    return np.array([p.numpy() for p in q]), float(tot), n


def predictive_loglik(mdl, obs):
    """One-step predictive log-likelihood of each reading before assimilating it (sum log Z), label-free."""
    with torch.no_grad():
        tot, n, _, _ = mdl.filter(obs)
    return float(tot), n
