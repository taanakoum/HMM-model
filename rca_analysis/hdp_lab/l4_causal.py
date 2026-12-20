"""L4: causal discovery for the RCA layer (PCMCI+ per tool, pooled multi-tool PCMCI+ with tool as context-free
shared graph, LOTO stability). Results are HYPOTHESES about lagged dependencies, not causal findings.

Variables per pass (pass-end order, one tool at a time; all label-free inputs except wear, which is a measured
state, never a label):
  dW      measured flank-wear increment (um, current minus previous reading)
  Frms    force level: mean over axes of the wp02 bank's first value (RMS-type), standardised per tool
  Fspec   force spectral shape: mean over axes of the bank's second value, standardised per tool
  Ichg    photo change: cosine distance of DINOv2 CLS to the previous pass (tool appearance change)
Detrending (literature lesson: nonstationary cumulative wear): first differences for levels, increments for wear,
then per-tool standardisation. Tests: ParCorr (linear partial correlation) and CMIknn (conditional mutual
information, the "CMI" in the user's 'PCMI'), tau_max = 3, pc_alpha = 0.2, alpha_level = 0.05.

Stability: the pooled graph is re-estimated 10 times leaving one tool out (multiple-datasets mode of tigramite:
each tool is a separate dataset, a shared graph is assumed); an edge is reported only if found in >= 8 of 10.
Questions it answers for the plan (section 2.4 covariate rule):
  Q1  does force lead wear increments (load -> wear) or does wear lead force (wear -> force)?
  Q2  do photo changes precede or follow wear increments?

    python -B -m rca_analysis.hdp_lab.l4_causal [--test parcorr|cmiknn]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wp09 import paths  # noqa: E402

from . import features as FE  # noqa: E402
from .l1_process import DS, OUT  # noqa: E402

VARS = ("dW", "dFrms", "dFspec", "Ichg")
TAU_MAX = 3


def series(data, dino, readings):
    out = {}
    for u, d in data.items():
        # every 4th event carries no force (pattern FF.F): differencing on the full grid leaves no complete
        # tau_max window, so the series is built on force-bearing events only (wear and photo exist at all events)
        keep = np.isfinite(d.absolute[:, :, 0]).any(1)
        w = np.array([readings[u].get(str(e), np.nan) for e in d.ids])[keep]
        a = d.absolute[keep]  # (n_force, 3, 8)
        frms = np.nanmean(a[:, :, 0], 1)
        fspec = np.nanmean(a[:, :, 1], 1)
        cls = dino[u][keep, 0].astype(float)
        cls = cls / np.linalg.norm(cls, axis=1, keepdims=True)
        ichg = np.r_[np.nan, 1 - np.sum(cls[1:] * cls[:-1], 1)]
        X = np.column_stack([np.r_[np.nan, np.diff(w)], np.r_[np.nan, np.diff(frms)], np.r_[np.nan, np.diff(fspec)], ichg])
        pos = (np.flatnonzero(keep) % 4)[1:]
        X = X[1:]
        ok = np.isfinite(X).all(1)
        X = np.where(ok[:, None], X, np.nan)
        # remove the operation-cycle seasonality (position in the 4-event cycle), per tool and variable; without it
        # every variable shows the same -/+ lag-1/lag-3 pattern of the machining schedule (first ParCorr run)
        for p in np.unique(pos):
            X[pos == p] -= np.nanmean(X[pos == p], 0)
        mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-9
        out[u] = (X - mu) / sd
    return out


def pcmci_graph(S, tools, test):
    from tigramite import data_processing as pp
    from tigramite.pcmci import PCMCI
    if test == "parcorr":
        from tigramite.independence_tests.parcorr import ParCorr
        ci = ParCorr(significance="analytic")
    else:
        from tigramite.independence_tests.cmiknn import CMIknn
        ci = CMIknn(significance="shuffle_test", knn=0.2, shuffle_neighbors=5, sig_samples=200,
                    sig_blocklength=1)  # explicit: the automatic block length calls scipy MINPACK, which crashes natively in p14-lab (0xc06d007f)
    frame = pp.DataFrame({j: np.nan_to_num(S[u], nan=999.0) for j, u in enumerate(tools)}, analysis_mode="multiple",
                         var_names=list(VARS), missing_flag=999.0)
    res = PCMCI(dataframe=frame, cond_ind_test=ci, verbosity=0).run_pcmciplus(tau_min=0, tau_max=TAU_MAX, pc_alpha=0.2)
    g, p, v = res["graph"], res["p_matrix"], res["val_matrix"]
    edges = {}
    for i in range(len(VARS)):
        for j in range(len(VARS)):
            for t in range(TAU_MAX + 1):
                if g[i, j, t] not in ("", "<--") and not (t == 0 and i > j):
                    edges[f"{VARS[i]}(t-{t}) {g[i, j, t]} {VARS[j]}"] = dict(p=float(p[i, j, t]), val=float(v[i, j, t]))
    return edges


def run(test):
    readings = paths.wear_readings(DS)
    data, dino = FE.load_all()
    S = series(data, dino, readings)
    tools = sorted(S, key=lambda u: int(u[1:]))
    full = pcmci_graph(S, tools, test)
    counts = {}
    for u in tools:
        for e in pcmci_graph(S, [v for v in tools if v != u], test):
            counts[e] = counts.get(e, 0) + 1
    stable = {e: dict(full.get(e, {}), loto_frequency=c / len(tools)) for e, c in counts.items() if c >= 8}
    res = dict(test=test, tau_max=TAU_MAX, variables=VARS, full_graph=full, stable_edges=stable,
               note="hypotheses only: few units, nonstationary wear, possible latent confounders; "
                    "time step = consecutive force-bearing events (3 of every 4 events, irregular)")
    (OUT / f"l4_{test}.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="parcorr", choices=("parcorr", "cmiknn"))
    r = run(ap.parse_args().test)
    print("stable edges (>= 8/10 LOTO):")
    for e, d in sorted(r["stable_edges"].items(), key=lambda x: -x[1]["loto_frequency"]):
        print(f"  {e}: freq {d['loto_frequency']:.1f} val {d.get('val', float('nan')):+.2f} p {d.get('p', float('nan')):.3f}")
