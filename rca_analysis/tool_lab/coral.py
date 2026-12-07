"""One prefix-adaptation experiment: CORAL (SKADA's second-order alignment) on the P-arm design.

Per validation tool, causally:
  * target sample  = the tool's own events at operations <= 4 (the A1r prefix), label-free;
  * source sample  = the fit tools' events at operations <= 4 (same early-life range);
  * A = Cs^(-1/2) Ct^(1/2) with SKADA's shrunk covariances ((1 - reg) C + reg tr(C)/k I) maps source
    z-scores onto the target covariance (CORALAdapter's transform); means move source-early -> target-early;
  * the ridge is refit on the transformed source rows with the P-arm penalty, and predicts the target's
    events after operation 4. Events at operations <= 4 keep the unadapted prediction (no prefix yet).
Variants: `mean` (A = I, first moment only) and `coral` (reg as given). Control: the unadapted P arm on
exactly the same scored events. The whole held-out trajectory is never used (that would be transductive).
"""

import numpy as np

from . import harness as H

Q = 4


def spd_power(c, power):
    """C^power for a symmetric positive semi-definite matrix (eigendecomposition; eigenvalues floored)."""
    w, v = np.linalg.eigh((c + c.T) / 2)
    return (v * np.maximum(w, 1e-12) ** power) @ v.T


def shrunk_cov(X, reg):
    """SKADA / scikit-learn shrunk covariance: (1 - reg) C + reg tr(C)/k I, C the biased empirical covariance."""
    c = np.atleast_2d(np.cov(X, rowvar=False, bias=True))
    return (1 - reg) * c + reg * np.trace(c) / len(c) * np.eye(len(c))


def coral_matrix(Xs, Xt, reg):
    """A with (Xs - mean) A having the target covariance (SKADA CORALAdapter, float reg in [0, 1])."""
    return spd_power(shrunk_cov(Xs, reg), -0.5) @ spd_power(shrunk_cov(Xt, reg), 0.5)


def run(ds, data, labels, fold, p_rows, reg=0.5, audit=None):
    penalty = {r["rotation"]: r["penalty"] for r in p_rows}
    out = []
    for r, rot in enumerate(fold["inner"]):
        train, val = rot["train"], rot["validation"]
        ctx = H.context({u: data[u] for u in train}, H.ARMS["P"])
        designs = {u: H.design(data[u], "P", ctx) for u in train + val}
        lab = {u: H.labelled(data[u], labels[u]) for u in train + val}
        sc = H.Scaler.fit([designs[u][0][lab[u][0]] for u in train])
        k = len(sc.mean)
        Z = {u: sc.apply(*designs[u]) for u in train + val}  # [z (k), known (k), flags]
        src_early = np.vstack([Z[u][(data[u].operation <= Q) & data[u].force, :k] for u in train])
        base_coef, base_b = H.solve_weighted(np.vstack([Z[u][lab[u][0]] for u in train]),
                                             [lab[u][1] for u in train], penalty[r])
        for u in val:
            idx, y = lab[u]
            tgt_early = Z[u][(data[u].operation <= Q) & data[u].force, :k]
            late = data[u].operation[idx] > Q
            base = np.maximum(0, 100 * (base_b + Z[u][idx] @ base_coef))
            row = dict(rotation=r, tool=u, n_prefix=len(tgt_early), n_scored=int(late.sum()),
                       mae_P=float(np.mean(abs(base - y))))
            for name, A in (("mean", np.eye(k)),
                            ("coral", coral_matrix(src_early, tgt_early, reg) if len(tgt_early) >= 2 else None)):
                if A is None:
                    row["mae_" + name] = row["mae_P"]
                    continue
                mu_s, mu_t = src_early.mean(0), tgt_early.mean(0)
                Xs = []
                for v in train:
                    z = Z[v][lab[v][0]].copy()
                    z[:, :k] = (z[:, :k] - mu_s) @ A + mu_t
                    Xs.append(z)
                coef, b = H.solve_weighted(np.vstack(Xs), [lab[v][1] for v in train], penalty[r])
                pred = base.copy()
                pred[late] = np.maximum(0, 100 * (b + Z[u][idx][late] @ coef))
                row["mae_" + name] = float(np.mean(abs(pred - y)))
            if audit is not None:
                audit.log(ds=ds, rotation=r, arm="P+CORAL", phase="adapt", penalty=penalty[r], fit_scope=train,
                          query_scope=[u], ctx_scope=ctx["fit_tools"], target_prefix_ops=f"<= {Q}")
            out.append(row)
    return out
