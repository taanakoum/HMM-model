"""D05/D06/D08/D09 outcome experts (spec section 7.4), trained on fit tools' cross-fitted descriptor streams with
their own RUL labels; early stopping on the monitor tool's NLL.

Lognormal family on t = RUL (s), shifted by C:  log(t + C) ~ N(mu + delta_k, sigma_k^2)
  state-free (D05):  inputs [8 rate descriptors, tau/ks, latest wear]  -> (mu, sigma); one component.
  shared   (control): same + pi as INPUTS, one component (no state-specific outcome).
  hmm      (D06):     same + pi; S(t) = sum_k pi_k [1 - Phi((log(t+C) - mu - delta_k) / sigma_k)],
                      sigma_k = sigma exp(eps_k); 0.001 sum delta_k^2.
Piecewise exponential (D08): K=8 bins, internal edges from fit residual-time quantiles with 300/600 s inserted;
  lambda_j = (softplus(a_j) + 1e-6)/1000; exact-event loss H(t) - log lambda_{j(t)}.
Tail weight (D09): per-row weight 1 + exp(-T/600), normalised within each training tool.
Network: input -> 32 (GELU, dropout 0.1) -> outputs. AdamW 1e-3, wd 1e-2, full batch, tool-balanced loss.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import C_LOG

LOG2PI = math.log(2 * math.pi)


class Net(nn.Module):
    def __init__(self, d, out):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, out))

    def forward(self, x):
        return self.f(x)


class Expert:
    def __init__(self, kind, K=3, family="lognormal", edges=None, seed=0, lr=1e-2):
        self.lr = lr
        self.kind, self.K, self.family, self.seed = kind, K, family, seed
        self.edges = edges

    # ------------------------------------------------------------ features
    def _x(self, rows):
        X = np.concatenate([rows["desc"], rows["tau"][:, None] / 1000.0, rows["lastw"][:, None]], 1)
        if self.kind in ("shared", "hmm"):
            X = np.concatenate([X, rows["pi"]], 1)
        return X

    def _z(self, X):
        # standardised with fit-tool statistics, clipped to +-5 (empty evidence must not extrapolate wildly)
        return np.clip((X - self.mu_x) / self.sd_x, -5.0, 5.0)

    # ------------------------------------------------------------ losses
    def _nll(self, out, t, w):
        if self.family == "pe":
            rate = (F.softplus(out) + 1e-6) / 1000.0
            b = self.b
            width = torch.cat([b[1:] - b[:-1], torch.tensor([float("inf")], dtype=b.dtype)])
            d = (t[:, None] - b[None]).clamp_min(0)
            H = (rate * torch.minimum(d, width[None])).sum(1)
            j = torch.bucketize(t, b[1:], right=True)
            ll = -(H - torch.log(rate.gather(1, j[:, None]).squeeze(1)))
            return -(w * ll).sum()
        lt = torch.log(t + C_LOG)
        mu, ls = out[:, 0] + self.mu0, out[:, 1] + self.ls0
        if self.kind == "hmm":
            delta, eps = self.delta, self.eps
            sk = torch.exp(ls[:, None] + eps[None])
            z = (lt[:, None] - mu[:, None] - delta[None]) / sk
            comp = -0.5 * z * z - torch.log(sk) - 0.5 * LOG2PI
            ll = torch.logsumexp(torch.log(self.pi_t + 1e-12) + comp, 1) - lt
            reg = 0.001 * (delta ** 2).sum()
            return -(w * ll).sum() + reg
        s = torch.exp(ls)
        z = (lt - mu) / s
        ll = -0.5 * z * z - torch.log(s) - 0.5 * LOG2PI - lt
        return -(w * ll).sum()

    # ------------------------------------------------------------ fit
    def fit(self, rows_fit, rows_mon, max_steps=400, patience=40, tail_weight=False):
        torch.manual_seed(self.seed)
        X = self._x(rows_fit)
        self.mu_x, self.sd_x = X.mean(0), X.std(0) + 1e-6
        Xt = torch.tensor(self._z(X), dtype=torch.float32)
        ly = np.log(rows_fit["y"] + C_LOG)
        self.mu0, self.ls0 = float(ly.mean()), float(np.log(ly.std() + 1e-3))
        t = torch.tensor(rows_fit["y"], dtype=torch.float32)
        tools = rows_fit["tool"]
        w = np.zeros(len(t))
        for u in np.unique(tools):
            s = tools == u
            ww = 1 + np.exp(-rows_fit["y"][s] / 600.0) if tail_weight else np.ones(s.sum())
            w[s] = ww / ww.sum()
        w = torch.tensor(w / len(np.unique(tools)), dtype=torch.float32)
        if self.family == "pe":
            q = np.quantile(rows_fit["y"], np.linspace(0, 1, 9)[1:-1])
            e = np.unique(np.r_[0.0, q])
            for h in (300.0, 600.0):  # replace the nearest distinct edge
                if h not in e:
                    k = int(np.argmin(np.abs(e[1:] - h))) + 1
                    e[k] = h
            self.b = torch.tensor(np.unique(e), dtype=torch.float32)
            out = len(self.b)
        else:
            out = 2
        self.net = Net(X.shape[1], out)
        params = list(self.net.parameters())
        if self.kind == "hmm":
            self.delta = nn.Parameter(torch.zeros(self.K))
            self.eps = nn.Parameter(torch.zeros(self.K))
            params += [self.delta, self.eps]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-2)
        Xm = torch.tensor(self._z(self._x(rows_mon)), dtype=torch.float32)
        tm = torch.tensor(rows_mon["y"], dtype=torch.float32)
        wm = torch.full((len(tm),), 1.0 / len(tm))
        best, state, wait, self.best_step = np.inf, None, 0, 0
        pi_fit = torch.tensor(rows_fit["pi"], dtype=torch.float32) if self.kind == "hmm" else None
        pi_mon = torch.tensor(rows_mon["pi"], dtype=torch.float32) if self.kind == "hmm" else None
        for step in range(max_steps):
            self.net.train()
            opt.zero_grad()
            self.pi_t = pi_fit
            self._nll(self.net(Xt), t, w).backward()
            opt.step()
            self.net.eval()
            with torch.no_grad():
                self.pi_t = pi_mon
                m = float(self._nll(self.net(Xm), tm, wm))
            if m < best - 1e-4:
                best, wait, self.best_step = m, 0, step
                state = ({k: v.clone() for k, v in self.net.state_dict().items()},
                         (self.delta.detach().clone(), self.eps.detach().clone()) if self.kind == "hmm" else None)
            else:
                wait += 1
                if wait >= patience:
                    break
        self.net.load_state_dict(state[0])
        if self.kind == "hmm":
            self.delta.data, self.eps.data = state[1]
        self.monitor_nll = best
        return self

    # ------------------------------------------------------------ predict
    def predict(self, rows):
        """Return dict of arrays: med, mean, lo (q05), hi (q95), risk300, risk600, and nll if rows has y."""
        X = torch.tensor(self._z(self._x(rows)), dtype=torch.float32)
        self.net.eval()
        with torch.no_grad():
            out = self.net(X).double().numpy()
        n = len(X)
        grid = np.r_[0.0, np.geomspace(1.0, 2e5, 1200)]
        if self.family == "pe":
            rate = (np.log1p(np.exp(out)) + 1e-6) / 1000.0
            b = self.b.double().numpy()
            width = np.r_[np.diff(b), np.inf]
            d = np.clip(grid[None, :, None] - b[None, None], 0, None)
            Hg = (rate[:, None] * np.minimum(d, width[None, None])).sum(2)
            cdf = 1 - np.exp(-Hg)
        else:
            mu, s = out[:, 0] + self.mu0, np.exp(out[:, 1] + self.ls0)
            lg = np.log(grid + C_LOG)
            from scipy.special import ndtr as Phi
            if self.kind == "hmm":
                pi = rows["pi"]
                dl, ep = self.delta.detach().double().numpy(), self.eps.detach().double().numpy()
                cdf = np.zeros((n, len(grid)))
                for k in range(self.K):
                    cdf += pi[:, k:k + 1] * Phi((lg[None] - mu[:, None] - dl[k]) / (s[:, None] * np.exp(ep[k])))
            else:
                cdf = Phi((lg[None] - mu[:, None]) / s[:, None])
            # mass below 0 s (log(C) lower bound) is assigned to t = 0
        cdf = np.maximum.accumulate(np.clip(cdf, 0, 1), axis=1)

        def q(p):
            j = np.argmax(cdf >= p, axis=1)
            j = np.where(cdf[:, -1] < p, len(grid) - 1, j)
            lo_i = np.maximum(j - 1, 0)
            c0, c1 = cdf[np.arange(n), lo_i], cdf[np.arange(n), j]
            g0, g1 = grid[lo_i], grid[j]
            f = np.where(c1 > c0, (p - c0) / np.maximum(c1 - c0, 1e-12), 0.0)
            return g0 + f * (g1 - g0)
        surv = 1 - cdf
        mean = np.trapezoid(surv, grid, axis=1)
        r = dict(med=q(0.5), lo=q(0.05), hi=q(0.95), mean=mean,
                 risk300=np.array([np.interp(300.0, grid, c) for c in cdf]),
                 risk600=np.array([np.interp(600.0, grid, c) for c in cdf]))
        if "y" in rows and rows["y"] is not None:
            # density by finite difference on the grid around y (common reference measure: seconds)
            y = rows["y"]
            dens = []
            for i in range(n):
                k = np.searchsorted(grid, y[i])
                k = min(max(k, 1), len(grid) - 1)
                dens.append(max((cdf[i, k] - cdf[i, k - 1]) / (grid[k] - grid[k - 1]), 1e-12))
            r["nll"] = -np.log(np.array(dens))
        return r
