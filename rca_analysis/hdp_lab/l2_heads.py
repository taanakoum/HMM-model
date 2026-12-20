"""L2: label-free FM-HDP in the lab. MLP wear heads (no PCA) on force descriptors and DINOv2 photo features,
cross-fitted measurement model, gamma-process particle filter over (W, theta, per-tool sensor offsets).

Per protocol v8 inner rotation (LOTO folds, inner out-of-fold only):
  roles     validation tool = predicted; monitor = first remaining training tool in sha256('wp09-monitor|ds|k|r|tool')
            order (wp09.train.roles_split); fit = the rest. Heads and calibration use fit tools only (monitor only
            for early stopping); the process parameters come from L1b (same rotation, training tools' readings).
  S3 heads  per modality MLP d -> 32 -> 1 (GELU, dropout 0.1), tool-balanced standardisation on fit tools,
            loss Huber(r/100 - w/100) + Huber of within-tool increments (pairs 1..10 passes apart),
            AdamW 1e-3, weight decay 1e-2, <= 300 epochs, patience 30 on the monitor tool's wear MAE.
  S4 calib  leave-one-fit-tool-out heads -> out-of-fold readouts r_hat; r_hat = a + b w by least squares;
            within-tool residual sd sigma; between-tool offset sd tau (method of moments).
  filter    particles (W, theta, o_F, o_I): force readout of pass p scored at its pass end, photo readout of pass p
            at its inspection (after the pass end); Liu-West moves on (theta, o); RUL from the exact gamma survival.
Modalities: F (36-value wp02 bank), I (DINOv2 CLS + mean of 8 pools, 768), F+I.

    python -B -m rca_analysis.hdp_lab.l2_heads
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wp02.data import CLOCK, Release  # noqa: E402
from wp09 import inspection as INS, paths  # noqa: E402

from . import features as FE  # noqa: E402
from .l1_process import DS, LW_A, OUT, lam, metrics, survival_summary  # noqa: E402

N = 3000
MODS = {"F": ("F",), "I": ("I",), "FI": ("F", "I")}


def monitor_of(k, r, rest):
    return sorted(rest, key=lambda u: hashlib.sha256(f"wp09-monitor|{DS}|{k}|{r}|{u}".encode()).digest())[0]


def feats(data, dino):
    """{m: {tool: (ids, X (n, d) with NaN rows where absent)}}"""
    F, I = {}, {}
    for u, d in data.items():
        F[u] = np.concatenate([d.absolute.reshape(len(d.ids), -1), d.joint], 1)
        F[u][~d.force] = np.nan
        I[u] = np.concatenate([dino[u][:, 0], dino[u][:, 1:].mean(1)], 1).astype(float)
    return {"F": F, "I": I}


class Head(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1) * 100.0  # um


def train_head(X, w, fit, mon, seed):
    """X, w: {tool: arrays}; returns predict(x) -> um. Tool-balanced standardisation on fit tools."""
    torch.manual_seed(seed)
    rows = {u: np.isfinite(X[u]).all(1) & np.isfinite(w[u]) for u in fit + [mon]}
    mu = np.mean([X[u][rows[u]].mean(0) for u in fit], 0)
    sd = np.sqrt(np.mean([X[u][rows[u]].var(0) + (X[u][rows[u]].mean(0) - mu) ** 2 for u in fit], 0)) + 1e-6
    T = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)  # noqa: E731
    xs = [T(X[u][rows[u]]) for u in fit]
    ws = [torch.tensor(w[u][rows[u]], dtype=torch.float32) for u in fit]
    pairs = []
    for i, x in enumerate(xs):
        n = len(x)
        a, b = np.triu_indices(n, 1)
        keep = (b - a) <= 10
        pairs.append((torch.tensor(a[keep]), torch.tensor(b[keep])))
    xm, wm = T(X[mon][rows[mon]]), w[mon][rows[mon]]
    head = Head(X[fit[0]].shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    hub = nn.HuberLoss(delta=0.1)
    best, best_state, wait = np.inf, None, 0
    for ep in range(300):
        head.train()
        opt.zero_grad()
        loss = 0.0
        for x, y, (a, b) in zip(xs, ws, pairs):
            r = head(x)
            loss = loss + hub(r / 100, y / 100) + hub((r[a] - r[b]) / 100, (y[a] - y[b]) / 100)
        (loss / len(xs)).backward()
        opt.step()
        head.eval()
        with torch.no_grad():
            m = float(np.mean(np.abs(head(xm).numpy() - wm)))
        if m < best - 1e-3:
            best, best_state, wait = m, {k: v.clone() for k, v in head.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 30:
                break
    head.load_state_dict(best_state)
    head.eval()

    def predict(x):
        out = np.full(len(x), np.nan)
        ok = np.isfinite(x).all(1)
        if ok.any():
            with torch.no_grad():
                out[ok] = head(T(x[ok])).numpy()
        return out
    return predict, best


def calibrate(X, w, fit, mon, seed):
    """Cross-fitted measurement model: out-of-fold readouts of each fit tool -> a, b, sigma, tau."""
    rh, ww, tool = [], [], []
    for u in fit:
        pred, _ = train_head(X, w, [v for v in fit if v != u], mon, seed)
        r = pred(X[u])
        ok = np.isfinite(r) & np.isfinite(w[u])
        rh.append(r[ok])
        ww.append(w[u][ok])
        tool += [u] * int(ok.sum())
    rh, ww, tool = np.concatenate(rh), np.concatenate(ww), np.array(tool)
    b, a = np.polyfit(ww, rh, 1)
    res = rh - a - b * ww
    means = np.array([res[tool == u].mean() for u in fit])
    within = np.mean([res[tool == u].var(ddof=1) for u in fit])
    n_avg = np.mean([np.sum(tool == u) for u in fit])
    tau2 = max(means.var(ddof=1) - within / n_avg, 1.0)
    return dict(a=float(a), b=float(max(b, 0.05)), sigma=float(np.sqrt(within)), tau=float(np.sqrt(tau2)),
                oof_wear_mae=float(np.mean(np.abs((rh - a) / max(b, 0.05) - ww))))


def forecast(P, events, obs, meas, Wstar, horizon, seed):
    """obs: {m: {pass-end event_id: readout}}; force of pass p used at that pass end, photo of pass p at its
    inspection. meas: {m: calibration}."""
    rng = np.random.default_rng(seed)
    W = np.maximum(rng.normal(P["w0"], P["s0"], N), 0.0)
    th = rng.normal(P["mu"], P["sigma"], N)
    off = {m: rng.normal(0, meas[m]["tau"], N) for m in meas}
    wt = np.full(N, 1.0 / N)
    t_state, out, pending = 0.0, [], {}

    def update(m, r):
        nonlocal wt, W, th, off
        c = meas[m]
        ll = -0.5 * ((r - c["a"] - c["b"] * W - off[m]) / c["sigma"]) ** 2
        wt = wt * np.exp(ll - ll.max())
        wt /= wt.sum()
        if 1.0 / np.sum(wt ** 2) < N / 2:
            idx = np.searchsorted(np.cumsum(wt), (rng.random() + np.arange(N)) / N).clip(0, N - 1)
            W, th = W[idx], th[idx]
            off = {k: v[idx] for k, v in off.items()}
            for name in ["th"] + list(off):
                v = th if name == "th" else off[name]
                mv, vv = v.mean(), v.var()
                nv = LW_A * v + (1 - LW_A) * mv + rng.normal(0, np.sqrt((1 - LW_A ** 2) * vv), N)
                if name == "th":
                    th = nv
                else:
                    off[name] = nv
            wt = np.full(N, 1.0 / N)

    for e in events:
        if e["kind"] == "pass_end":
            tau = float(e["tau_s"])
            dL = lam(tau, P["c"]) - lam(t_state, P["c"])
            if dL > 0:
                W = W + rng.gamma(np.exp(th) * dL / P["xi2"], P["xi2"])
            t_state = max(tau, t_state)
            if "F" in meas and e["event_id"] in obs["F"] and np.isfinite(obs["F"][e["event_id"]]):
                update("F", obs["F"][e["event_id"]])
            mean, (lo, med, hi) = survival_summary(W, th, wt, tau, P, Wstar, horizon)
            out.append((e["event_id"], tau, mean, med, lo, hi))
            pending[e["event_id"].split("/")[0]] = e["event_id"]
        else:
            eid = pending.pop(e["event_id"].split("/")[0], None)
            if eid and "I" in meas and eid in obs["I"] and np.isfinite(obs["I"][eid]):
                update("I", obs["I"][eid])
    return out


def run():
    rel = Release()
    folds = rel.read(f"{DS}/folds.json")
    events = rel.read(f"{DS}/{CLOCK[DS]}/inputs.json")
    targets = rel.read(f"{DS}/{CLOCK[DS]}/targets.json")
    Wstar = INS.threshold(targets)
    tails = {t["tool"]: t for t in targets["tails"]}
    lab = {r["event_id"]: r["rul_s"] for r in targets["landmarks"] if r["rul_valid"]}
    readings = paths.wear_readings(DS)
    data, dino = FE.load_all()
    X = feats(data, dino)
    wear = {u: np.array([readings[u].get(str(e), np.nan) for e in data[u].ids]) for u in data}
    ids = {u: [str(e) for e in data[u].ids] for u in data}
    by_tool = {u: [e for e in events if e["tool"] == u] for u in data}
    l1 = {(p["fold"], p["role"]): p for p in json.loads((OUT / "l1.json").read_text())["params"]}
    per = {name: {} for name in MODS}
    diag = []
    for k, fold in enumerate(folds):
        for r in range(4):
            val = fold["inner"][r]["validation"][0]
            rest = sorted(set(fold["train"]) - {val})
            mon = monitor_of(k, r, rest)
            fit = [u for u in rest if u != mon]
            P = l1[(k, f"inner{r}")]
            # training tools' wear only before their endpoint (label scope), as in L1
            w_fit = {u: np.where(data[u].tau <= tails[u]["endpoint_s"], wear[u], np.nan) for u in rest}
            meas, obs = {}, {}
            for m in ("F", "I"):
                pred, mon_mae = train_head(X[m], w_fit, fit, mon, seed=k * 10 + r)
                meas[m] = calibrate(X[m], w_fit, fit, mon, seed=k * 10 + r)
                rv = pred(X[m][val])
                obs[m] = dict(zip(ids[val], rv))
                ok = np.isfinite(rv) & np.isfinite(wear[val])
                meas[m]["val_wear_mae"] = float(np.mean(np.abs((rv[ok] - meas[m]["a"]) / meas[m]["b"] - wear[val][ok])))
                meas[m]["monitor_mae"] = mon_mae
            diag.append(dict(fold=k, role=f"inner{r}", val=val, monitor=mon, meas=meas))
            life = float(np.mean([tails[u]["endpoint_s"] for u in rest]))
            horizon = 2 * max(tails[u]["endpoint_s"] for u in rest)
            for name, mods in MODS.items():
                rows = forecast(P, by_tool[val], obs, {m: meas[m] for m in mods}, Wstar, horizon, seed=k * 10 + r)
                keep = [x for x in rows if x[0] in lab]
                per[name].setdefault(val, []).append(metrics(keep, [lab[x[0]] for x in keep], life))
            print(f"fold {k} inner{r} val {val}: wear MAE F {meas['F']['val_wear_mae']:.1f} I {meas['I']['val_wear_mae']:.1f} um",
                  flush=True)
    summary = {}
    for name, tools in per.items():
        pt = {u: {kk: float(np.mean([m[kk] for m in v])) for kk in ("mae_mean", "mae_median", "elapsed_mae", "cov90", "bias", "jitter")}
              for u, v in tools.items()}
        thirds = {}
        for nm in ("early", "mid", "late"):
            vals = [m[nm] for v in tools.values() for m in v if m[nm] is not None]
            thirds[nm] = dict(mae=float(np.mean([a for a, _, _ in vals])), elapsed=float(np.mean([b for _, b, _ in vals])),
                              cov90=float(np.mean([c for _, _, c in vals])))
        summary[name] = dict({kk: float(np.mean([p[kk] for p in pt.values()])) for kk in next(iter(pt.values()))},
                             thirds=thirds, per_tool=pt)
    wear_mae = {m: float(np.mean([d["meas"][m]["val_wear_mae"] for d in diag])) for m in ("F", "I")}
    (OUT / "l2.json").write_text(json.dumps(dict(scope="inner out-of-fold, v8 LOTO folds, label-free heads",
                                                  summary=summary, val_wear_mae=wear_mae, diag=diag), indent=1))
    return summary, wear_mae


if __name__ == "__main__":
    s, wm = run()
    print("validation wear MAE (um):", {k: round(v, 1) for k, v in wm.items()})
    for name, v in s.items():
        print(name, {k: round(x, 3) for k, x in v.items() if isinstance(x, float)})
        print("   thirds", {k: {a: round(b, 3) for a, b in d.items()} for k, d in v["thirds"].items()})
