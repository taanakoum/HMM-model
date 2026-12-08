"""Inspection-informed first-passage RUL (IT-003): a SEPARATELY REPORTED setting, never part of the label-free model.

When inspections measure flank wear, the remaining time to the wear threshold W can be forecast from the tool's own
past readings. This is also the few-shot setting that does not reveal the lifetime (an exact RUL label does: see the
adaptation study's label_endpoint control); a wear reading only reveals the current state.

Model (Wiener degradation with random drift and Bayesian updating; Si, Wang, Hu & Zhou, EJOR 2011):
  * time transform Lambda = (tau / 1000 s)^c, c in C_GRID chosen on the fit tools' readings (per-tool linear fit);
  * per fit tool, OLS line w = a + mu * Lambda of its raw readings -> population prior N(m0, S0) over (a, mu);
    reading noise s_meas around each tool's own line; diffusion sigma_B^2 per unit Lambda from increments net of
    reading noise;
  * for a predicted tool at pass end i: conjugate posterior of (a, mu) from its readings STRICTLY BEFORE that pass
    end in the event stream (the photo/inspection of pass i comes after its pass end, as for the neural model);
  * draws: level l = a + mu Lambda_i; l >= W -> 0; mu <= 0 -> horizon; else Lambda-time to W is inverse Gaussian
    (mean (W - l) / mu, shape (W - l)^2 / sigma_B^2). Median and the 10-90 % interval.
Scope: priors use the role's training tools only (fit + monitor of an inner fit, all outer-training tools for the
refit); predicted tools contribute only their own past readings. Raw readings only, never smoothed values or labels.
Applies to MATWI unchanged given a readings file (configs/wp09.json wear_auxiliary.readings) and a threshold.

    python -B -m wp09.inspection run [--datasets nonastreda] [--mode measured]
    python -B -m wp09.inspection summary [--outer]      # inner OOF by default; --outer only in a milestone
"""

import argparse
import json
from dataclasses import dataclass

import numpy as np

from wp01.acquire import write_json
from wp02.data import CLOCK, ROOT, Release

from . import paths

C_GRID = (0.5, 0.75, 1.0, 1.5, 2.0)
TREF = 1000.0
DRAWS = 400
OUT = ROOT / "artifacts/wp09/inspection"
ROLES = ("inner0", "inner1", "inner2", "inner3", "refit")


@dataclass
class Prior:
    c: float
    m0: np.ndarray
    S0: np.ndarray
    s_obs: float
    sigma_b2: float
    horizon: float


def _line(lam, w):
    X = np.column_stack((np.ones_like(lam), lam))
    coef = np.linalg.lstsq(X, w, rcond=None)[0]
    return coef, w - X @ coef


def fit_prior(series, horizon):
    """series: {tool: (tau array, raw wear array)} of the TRAINING tools (>= 3 readings each)."""
    series = {u: (np.asarray(t, float), np.asarray(w, float)) for u, (t, w) in series.items() if len(t) >= 3}
    if len(series) < 2:
        raise ValueError("inspection prior needs at least 2 training tools with >= 3 readings")

    def rel_sse(c):
        return np.mean([np.sum(_line((t / TREF) ** c, w)[1] ** 2) / max(np.sum((w - w.mean()) ** 2), 1e-12)
                        for t, w in series.values()])
    c = min(C_GRID, key=rel_sse)
    lines, res, inc, dl = [], [], [], []
    for t, w in series.values():
        lam = (t / TREF) ** c
        coef, r = _line(lam, w)
        lines.append(coef)
        res.append(r)
        inc.append(np.diff(w) - coef[1] * np.diff(lam))
        dl.append(np.diff(lam))
    L = np.array(lines)
    s_obs = float(np.sqrt(np.mean(np.concatenate(res) ** 2)))
    inc, dl = np.concatenate(inc), np.concatenate(dl)
    sigma_b2 = float(max((np.sum(inc ** 2) - 2 * s_obs ** 2 * len(inc)) / max(dl.sum(), 1e-12), 0.0))
    return Prior(c, L.mean(0), np.cov(L, rowvar=False) + 1e-6 * np.eye(2), s_obs, sigma_b2, float(horizon))


def posterior(prior, lam, w, noise):
    P0 = np.linalg.inv(prior.S0)
    if len(lam) == 0:
        return prior.m0.copy(), prior.S0.copy()
    X = np.column_stack((np.ones_like(lam), lam))
    P = P0 + X.T @ X / noise ** 2
    cov = np.linalg.inv(P)
    return cov @ (P0 @ prior.m0 + X.T @ w / noise ** 2), cov


def rul_quantiles(prior, mean, cov, tau_now, W, rng):
    ab = rng.multivariate_normal(mean, (cov + cov.T) / 2, size=DRAWS, check_valid="ignore")
    lam_now = (tau_now / TREF) ** prior.c
    level = ab[:, 0] + ab[:, 1] * lam_now
    rul = np.full(DRAWS, prior.horizon)
    gap = W - level
    done = gap <= 0
    go = (~done) & (ab[:, 1] > 0)
    d = gap[go] / ab[:, 1][go]
    if prior.sigma_b2 > 0:
        d = rng.wald(d, gap[go] ** 2 / prior.sigma_b2)
    rul[go] = np.minimum(TREF * (lam_now + d) ** (1 / prior.c) - tau_now, prior.horizon)
    rul[done] = 0.0
    return float(np.median(rul)), float(np.quantile(rul, .1)), float(np.quantile(rul, .9))


def forecast_tool(prior, events, readings, W, noise=None, seed=0):
    """events: the tool's ordered input events (dicts with event_id, kind, tau_s); readings: {pass-end event_id: um}.
    Returns per pass end: (event_id, tau, median, q10, q90), using only readings of passes whose pass end AND
    inspection precede this pass end (strictly earlier in the stream)."""
    rng = np.random.default_rng(seed)
    noise = prior.s_obs if noise is None else noise
    seen_t, seen_w, out = [], [], []
    pending = {}
    for e in events:
        if e["kind"] == "pass_end":
            mean, cov = posterior(prior, (np.asarray(seen_t) / TREF) ** prior.c, np.asarray(seen_w), noise)
            out.append((e["event_id"], float(e["tau_s"]), *rul_quantiles(prior, mean, cov, float(e["tau_s"]), W, rng)))
            if e["event_id"] in readings:
                pending[e["event_id"].split("/")[0]] = (float(e["tau_s"]), readings[e["event_id"]])
        else:  # the inspection after pass j releases pass j's reading for LATER pass ends
            got = pending.pop(e["event_id"].split("/")[0], None)
            if got is not None:
                seen_t.append(got[0])
                seen_w.append(got[1])
    return out


def threshold(targets):
    ws = {t.get("threshold_um") for t in targets["tails"]}
    if len(ws) != 1 or None in ws:
        raise ValueError("labels carry no single wear threshold (threshold_um): inspection setting needs wear labels")
    return float(ws.pop())


def run(ds, k, role, readings=None, mode="measured", predict_readings=None, extra_noise_um=None):
    """predict_readings (mode 'sensor', IT-004): the predicted tools' readings replaced by estimates (e.g. the
    LoRA wear sensor's photo estimates); extra_noise_um widens the reading noise by the estimator's error.
    Training tools always contribute their measured readings to the prior."""
    rel = Release()
    fold = rel.read(f"{ds}/folds.json")[k]
    events = rel.read(f"{ds}/{CLOCK[ds]}/inputs.json")
    targets = rel.read(f"{ds}/{CLOCK[ds]}/targets.json")
    W = threshold(targets)
    if role == "refit":
        train, predict = sorted(fold["train"]), sorted(fold["test"])
    else:
        r = int(role[-1])
        predict = sorted(fold["inner"][r]["validation"])
        train = sorted(set(fold["train"]) - set(predict))
    readings = paths.wear_readings(ds) if readings is None else readings
    tails = {t["tool"]: t for t in targets["tails"]}
    by_tool = {u: [e for e in events if e["tool"] == u] for u in train + predict}
    series = {}
    for u in train:  # training tools: readings before their endpoint (the label scope of an inner fit)
        pts = [(e["tau_s"], readings[u][e["event_id"]]) for e in by_tool[u]
               if e["kind"] == "pass_end" and e["event_id"] in readings.get(u, {}) and e["tau_s"] <= tails[u]["endpoint_s"]]
        series[u] = (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
    life = float(np.mean([tails[u]["endpoint_s"] for u in train]))
    prior = fit_prior(series, horizon=3 * max(tails[u]["endpoint_s"] for u in train))
    lab = {r_["event_id"]: r_["rul_s"] for r_ in targets["landmarks"] if r_["rul_valid"]}
    unsealed = not bool(json.loads((ROOT / "configs/wp09.json").read_bytes()).get("seal_test", True))
    preds = {}
    noise = None if extra_noise_um is None else float(np.sqrt(prior.s_obs ** 2 + extra_noise_um ** 2))
    for u in predict:
        own = predict_readings.get(u, {}) if predict_readings is not None else readings.get(u, {})
        rows = forecast_tool(prior, by_tool[u], own, W, noise=noise, seed=k * 10 + (ROLES.index(role)))
        keep = [x for x in rows if x[0] in lab]  # scored pass ends only
        rec = dict(events=[x[0] for x in keep], tau_s=[x[1] for x in keep], median=[x[2] for x in keep],
                   lo=[x[3] for x in keep], hi=[x[4] for x in keep])
        if role != "refit" or unsealed:
            rec["y"] = [lab[e] for e in rec["events"]]
        preds[u] = rec
    out = dict(dataset=ds, fold=k, role=role, mode=mode, threshold_um=W, train_scope=train, predict_scope=predict,
               reading_noise_um=noise if noise is not None else prior.s_obs,
               life_s=life, prior=dict(c=prior.c, m0=prior.m0.tolist(), s_obs=prior.s_obs, sigma_b2=prior.sigma_b2),
               predictions=preds, note="inspection-informed setting: reported separately from the label-free model")
    dest = OUT / mode / ds / f"fold{k}" / f"{role}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_json(dest, out)
    return out


def tool_metrics(rec, life):
    """MAE of the median, elapsed-control MAE and 80 % coverage, overall and by life third (tau / endpoint)."""
    y, m, tau = (np.asarray(rec[k], float) for k in ("y", "median", "tau_s"))
    end = tau + y
    el = np.maximum(life - tau, 0)
    out = dict(mae=float(np.mean(np.abs(m - y))), elapsed_mae=float(np.mean(np.abs(el - y))),
               coverage80=float(np.mean((np.asarray(rec["lo"]) <= y) & (y <= np.asarray(rec["hi"])))), n=len(y))
    frac = tau / end
    for b, name in enumerate(("early", "mid", "late")):
        sel = (frac >= b / 3) & (frac < (b + 1) / 3)
        out[name] = (float(np.mean(np.abs(m[sel] - y[sel]))), float(np.mean(np.abs(el[sel] - y[sel])))) if sel.any() else None
    return out


def summary(mode="measured", outer=False):
    rows = {}
    for f in sorted((OUT / mode).glob("*/fold*/*.json")):
        r = json.loads(f.read_bytes())
        if (r["role"] == "refit") != outer:
            continue
        for u, rec in r["predictions"].items():
            if "y" in rec and rec["y"]:
                rows.setdefault(r["dataset"], {}).setdefault(u, []).append(tool_metrics(rec, r["life_s"]))
    res = {}
    for ds, tools in rows.items():
        per = {u: {k: float(np.mean([m[k] for m in v])) for k in ("mae", "elapsed_mae", "coverage80")} for u, v in tools.items()}
        thirds = {}
        for name in ("early", "mid", "late"):
            vals = [m[name] for v in tools.values() for m in v if m[name] is not None]
            thirds[name] = dict(mae=float(np.mean([a for a, _ in vals])), elapsed_mae=float(np.mean([b for _, b in vals]))) if vals else None
        res[ds] = dict(equal_tool_mae=float(np.mean([p["mae"] for p in per.values()])),
                       equal_tool_elapsed_mae=float(np.mean([p["elapsed_mae"] for p in per.values()])),
                       coverage80=float(np.mean([p["coverage80"] for p in per.values()])), thirds=thirds, per_tool=per,
                       scope="outer test (milestone only)" if outer else "inner out-of-fold")
    dest = OUT / mode / ("summary_outer.json" if outer else "summary_inner.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_json(dest, res)
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--datasets", nargs="+", default=None)
    r.add_argument("--mode", default="measured")
    s = sub.add_parser("summary")
    s.add_argument("--mode", default="measured")
    s.add_argument("--outer", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
        for ds in a.datasets or paths.run_datasets():
            if not paths.wear_readings(ds):
                print(f"{ds}: no wear readings configured; skipped")
                continue
            for k in range(len(Release().read(f"{ds}/folds.json"))):
                for role in ROLES:
                    run(ds, k, role, mode=a.mode)
                    print(f"{ds} fold {k} {role}: done", flush=True)
    else:
        print(json.dumps(summary(a.mode, a.outer), indent=1))


if __name__ == "__main__":
    main()
