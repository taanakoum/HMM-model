"""L3: does force<->photo contrastive alignment with WITHIN-TOOL negatives carry wear and drop tool identity?

Lab stand-in for plan stages S1/S2 (the pipeline trains adapters on encoder tokens; here projectors act on the
pooled lab features: F = 36-value wp02 bank, I = DINOv2 CLS + mean of 8 pools). Per v8 inner rotation, fit tools
only (monitor = early stopping, wp09.train.roles_split rule); the validation tool is never seen in training.

Variants (fixed before any result):
  base     standardised features, no projector
  xtool    symmetric InfoNCE, negatives = every other pass in the batch (other tools included)
  within   symmetric InfoNCE, negatives = passes of the SAME tool with |pass gap| >= 3
  within+  within + time-contrastive term per modality (same tool: |gap| <= 2 positive, >= 6 negative)
Projector per modality: d -> 64 -> 32 (GELU, LayerNorm), AdamW 1e-3, wd 1e-2, temperature learnable (init 0.1),
<= 200 epochs, patience 20 on the monitor tool's top-1 force->photo retrieval within that tool.
Metrics on the held-out validation tool / fit tools:
  wear_mae    ridge (alpha by fixed grid on monitor) from [z_F, z_I] fitted on fit tools' measured wear,
              MAE on the validation tool (um)
  inc_corr    correlation of predicted vs true within-tool wear increments over 5 passes (rate fidelity)
  tool_id     5-fold CV accuracy of a logistic tool-identity probe on fit tools' [z_F, z_I] (lower = less identity)
  chance      1 / number of fit tools

    python -B -m rca_analysis.hdp_lab.l3_contrast
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from wp02.data import CLOCK, Release  # noqa: E402
from wp09 import paths  # noqa: E402

from . import features as FE  # noqa: E402
from .l1_process import DS, OUT  # noqa: E402
from .l2_heads import feats, monitor_of  # noqa: E402

VARIANTS = ("base", "xtool", "within", "within+")
ALPHAS = (0.1, 1.0, 10.0, 100.0)


class Ridge:  # closed form (scikit-learn crashes natively next to torch in this environment)
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, x, y):
        self.mx, self.my = x.mean(0), y.mean()
        xc = x - self.mx
        self.w = np.linalg.solve(xc.T @ xc + self.alpha * np.eye(x.shape[1]), xc.T @ (y - self.my))
        return self

    def predict(self, x):
        return (x - self.mx) @ self.w + self.my


def tool_id_accuracy(x, y, folds=5, seed=0):
    """5-fold CV accuracy of an L2-regularised multinomial logistic probe (torch LBFGS)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    k = int(y.max()) + 1
    accs = []
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
        xt = torch.tensor((x[tr] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y[tr])
        lin = nn.Linear(x.shape[1], k)
        opt = torch.optim.LBFGS(lin.parameters(), max_iter=200)

        def closure():
            opt.zero_grad()
            loss = Fn.cross_entropy(lin(xt), yt) + 1e-2 * lin.weight.square().sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            pred = lin(torch.tensor((x[te] - mu) / sd, dtype=torch.float32)).argmax(1).numpy()
        accs.append(np.mean(pred == y[te]))
    return float(np.mean(accs))


class Proj(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 32), nn.LayerNorm(32))

    def forward(self, x):
        return Fn.normalize(self.net(x), dim=-1)


def standardise(X, fit):
    mu = np.mean([X[u].mean(0) for u in fit], 0)
    sd = np.sqrt(np.mean([X[u].var(0) + (X[u].mean(0) - mu) ** 2 for u in fit], 0)) + 1e-6
    return {u: (X[u] - mu) / sd for u in X}


def info_nce(zf, zi, tool, pas, mode, logit_scale):
    s = zf @ zi.T * logit_scale.exp()
    same = tool[:, None] == tool[None, :]
    gap = (pas[:, None] - pas[None, :]).abs()
    eye = torch.eye(len(zf), dtype=torch.bool)
    if mode == "xtool":
        allowed = torch.ones_like(same)
    else:
        allowed = (same & (gap >= 3)) | eye
    s = s.masked_fill(~allowed, -1e9)
    target = torch.arange(len(zf))
    return 0.5 * (Fn.cross_entropy(s, target) + Fn.cross_entropy(s.T, target))


def tcl(z, tool, pas, logit_scale):
    s = z @ z.T * logit_scale.exp()
    same = tool[:, None] == tool[None, :]
    gap = (pas[:, None] - pas[None, :]).abs()
    pos = same & (gap >= 1) & (gap <= 2)
    neg = same & (gap >= 6)
    loss, n = 0.0, 0
    for i in range(len(z)):
        p, q = s[i][pos[i]], s[i][neg[i]]
        if len(p) and len(q):
            loss = loss + (torch.logsumexp(torch.cat([p, q]), 0) - torch.logsumexp(p, 0))
            n += 1
    return loss / max(n, 1)


def train(XF, XI, fit, mon, mode, seed):
    torch.manual_seed(seed)
    pf, pi = Proj(XF[fit[0]].shape[1]), Proj(XI[fit[0]].shape[1])
    scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
    opt = torch.optim.AdamW(list(pf.parameters()) + list(pi.parameters()) + [scale], lr=1e-3, weight_decay=1e-2)
    T = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    xf = T(np.concatenate([XF[u] for u in fit]))
    xi = T(np.concatenate([XI[u] for u in fit]))
    tool = torch.tensor(np.concatenate([[j] * len(XF[u]) for j, u in enumerate(fit)]))
    pas = torch.tensor(np.concatenate([np.arange(len(XF[u])) for u in fit]))
    mf, mi = T(XF[mon]), T(XI[mon])
    best, state, wait = -1.0, None, 0
    for ep in range(200):
        pf.train(), pi.train()
        opt.zero_grad()
        zf, zi = pf(xf), pi(xi)
        loss = info_nce(zf, zi, tool, pas, mode, scale)
        if mode == "within+":
            loss = loss + 0.5 * (tcl(zf, tool, pas, scale) + tcl(zi, tool, pas, scale))
        loss.backward()
        opt.step()
        pf.eval(), pi.eval()
        with torch.no_grad():
            acc = float((pf(mf) @ pi(mi).T).argmax(1).eq(torch.arange(len(mf))).float().mean())
        if acc > best + 1e-4:
            best, state, wait = acc, ({k: v.clone() for k, v in pf.state_dict().items()},
                                      {k: v.clone() for k, v in pi.state_dict().items()}), 0
        else:
            wait += 1
            if wait >= 20:
                break
    pf.load_state_dict(state[0]), pi.load_state_dict(state[1])
    pf.eval(), pi.eval()
    return (lambda a: pf(T(a)).detach().numpy()), (lambda a: pi(T(a)).detach().numpy()), best


def evaluate(Z, wear, fit, mon, val):
    """Z: {tool: (n, d)}; wear: {tool: (n,)} with NaN where unknown/past endpoint for training tools."""
    def stack(us):
        x = np.concatenate([Z[u] for u in us])
        y = np.concatenate([wear[u] for u in us])
        ok = np.isfinite(y)
        return x[ok], y[ok]
    xf, yf = stack(fit)
    xm, ym = stack([mon])
    alpha = min(ALPHAS, key=lambda a: np.mean(np.abs(Ridge(alpha=a).fit(xf, yf).predict(xm) - ym)))
    model = Ridge(alpha=alpha).fit(np.concatenate([xf, xm]), np.concatenate([yf, ym]))
    yv = wear[val]
    ok = np.isfinite(yv)
    pv = model.predict(Z[val][ok])
    mae = float(np.mean(np.abs(pv - yv[ok])))
    dp, dy = pv[5:] - pv[:-5], yv[ok][5:] - yv[ok][:-5]
    inc = float(np.corrcoef(dp, dy)[0, 1]) if len(dp) > 3 else float("nan")
    xt = np.concatenate([Z[u] for u in fit])
    yt = np.concatenate([[j] * len(Z[u]) for j, u in enumerate(fit)])
    tool_id = tool_id_accuracy(xt, yt)
    return dict(wear_mae=mae, inc_corr=inc, tool_id=tool_id, chance=1 / len(fit))


def run():
    rel = Release()
    folds = rel.read(f"{DS}/folds.json")
    targets = rel.read(f"{DS}/{CLOCK[DS]}/targets.json")
    tails = {t["tool"]: t for t in targets["tails"]}
    readings = paths.wear_readings(DS)
    data, dino = FE.load_all()
    X = feats(data, dino)
    # paired passes only (force and photo both present); impute nothing
    keep = {u: np.isfinite(X["F"][u]).all(1) & np.isfinite(X["I"][u]).all(1) for u in data}
    wear_all = {u: np.array([readings[u].get(str(e), np.nan) for e in data[u].ids])[keep[u]] for u in data}
    res = {v: [] for v in VARIANTS}
    for k, fold in enumerate(folds):
        for r in range(4):
            val = fold["inner"][r]["validation"][0]
            rest = sorted(set(fold["train"]) - {val})
            mon = monitor_of(k, r, rest)
            fit = [u for u in rest if u != mon]
            XF = standardise({u: X["F"][u][keep[u]] for u in data}, fit)
            XI = standardise({u: X["I"][u][keep[u]] for u in data}, fit)
            wear = {u: np.where(data[u].tau[keep[u]] <= tails[u]["endpoint_s"], wear_all[u], np.nan) if u != val
                    else wear_all[u] for u in data}
            for v in VARIANTS:
                if v == "base":
                    Z = {u: np.concatenate([XF[u], XI[u]], 1) for u in data}
                    ret = None
                else:
                    f, i, ret = train(XF, XI, fit, mon, "xtool" if v == "xtool" else "within", seed=k * 10 + r) \
                        if v != "within+" else train(XF, XI, fit, mon, "within+", seed=k * 10 + r)
                    Z = {u: np.concatenate([f(XF[u]), i(XI[u])], 1) for u in data}
                m = evaluate(Z, wear, fit, mon, val)
                m.update(fold=k, role=f"inner{r}", val=val, monitor_retrieval=ret)
                res[v].append(m)
            print(f"fold {k} inner{r} " + " | ".join(f"{v}: {res[v][-1]['wear_mae']:.1f}um id {res[v][-1]['tool_id']:.2f}"
                                                     for v in VARIANTS), flush=True)
    summ = {}
    for v, rows in res.items():
        tools = sorted({x["val"] for x in rows})
        per = {u: {kk: float(np.nanmean([x[kk] for x in rows if x["val"] == u])) for kk in ("wear_mae", "inc_corr", "tool_id")}
               for u in tools}
        summ[v] = {kk: float(np.mean([p[kk] for p in per.values()])) for kk in ("wear_mae", "inc_corr", "tool_id")}
        summ[v]["chance"] = float(np.mean([x["chance"] for x in rows]))
        summ[v]["per_tool"] = per
    (OUT / "l3.json").write_text(json.dumps(dict(scope="inner out-of-fold, v8 LOTO folds", summary=summ, rows=res), indent=1))
    return summ


if __name__ == "__main__":
    for v, s in run().items():
        print(v, {k: round(x, 3) for k, x in s.items() if isinstance(x, float)})
