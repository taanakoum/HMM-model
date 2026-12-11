"""Protocol v8 (leave one tool out) inner comparison of IT-005: A1rwW and A1rwWF vs the same-folds reference A1rw.

Inner out-of-fold forecasts only (inner0..inner3 of the 10 outer folds; each tool is a validation tool in 4 outer
folds, its errors averaged per tool). Equal-tool MAE overall and by life third, last 600 s, bias, MAPE, the per-tool
bias vs true life correlation (root cause H-006), and a paired tool bootstrap of each arm minus A1rw. Never opens
refit files.   source rca_analysis/v8_env.sh && python3 rca_analysis/v8_compare.py [arms]
"""
import json
import sys
import numpy as np

sys.path.insert(0, "rca_analysis")
import a1rw_data as D  # noqa: E402

ARMS = (sys.argv[1].split(",") if len(sys.argv) > 1 else ["A1rw", "A1rwW", "A1rwWF"])


def per_tool(arm):
    out = {}
    for k in D.FOLDS:
        for r in range(4):
            p = D.fit_path(k, arm, f"inner{r}")
            if not p.exists():
                continue
            j = json.loads(p.read_bytes())
            for u in j["query_scope"]:
                pr = j["predictions"][u][D.NATURAL]
                y = np.array([np.nan if v is None else v for v in pr["y"]], float)
                x = np.array(pr["mean"], float)
                t = np.array(pr["tau_s"], float)
                ok = np.isfinite(y)
                y, x, t = y[ok], x[ok], t[ok]
                el = np.maximum(0, j["life_s"] - t)
                out.setdefault(u, []).append(dict(y=y, x=x, t=t, el=el))
    return out


def stats(recs):
    y = np.concatenate([r["y"] for r in recs]); x = np.concatenate([r["x"] for r in recs])
    t = np.concatenate([r["t"] for r in recs]); el = np.concatenate([r["el"] for r in recs])
    f = t / (t + y)
    e = x - y
    sel = lambda m: float(np.mean(abs(e[m]))) if m.any() else np.nan
    return dict(mae=float(np.mean(abs(e))), bias=float(np.mean(e)), first=sel(f < 1 / 3), mid=sel((f >= 1 / 3) & (f < 2 / 3)),
                last=sel(f >= 2 / 3), l600=sel(y <= 600), b600=float(np.mean(e[y <= 600])) if (y <= 600).any() else np.nan,
                mape=float(np.mean(abs(e[y > 0]) / y[y > 0]) * 100), el=float(np.mean(abs(el - y))), life=float(np.median(t + y)))


def main():
    data = {a: per_tool(a) for a in ARMS}
    tools = sorted(set.intersection(*[set(d) for d in data.values()]), key=lambda s: int(s[1:]))
    n = {a: sum(len(v) for v in d.values()) for a, d in data.items()}
    print("tools", len(tools), "| tool-fits per arm", n)
    S = {a: {u: stats(data[a][u]) for u in tools} for a in ARMS}
    keys = ("mae", "first", "mid", "last", "l600", "b600", "bias", "mape")
    print(f"{'arm':8}" + "".join(f"{k:>8}" for k in keys) + "   bias~life corr")
    life = np.array([S[ARMS[0]][u]["life"] for u in tools])
    for a in ARMS + ["elapsed"]:
        src = S[ARMS[0]] if a == "elapsed" else S[a]
        if a == "elapsed":
            print(f"{'elapsed':8}{np.mean([src[u]['el'] for u in tools]):8.0f}")
            continue
        vals = [np.nanmean([src[u][k] for u in tools]) for k in keys]
        corr = np.corrcoef(life, [src[u]["bias"] for u in tools])[0, 1]
        print(f"{a:8}" + "".join(f"{v:8.0f}" if k != "mape" else f"{v:7.1f}%" for k, v in zip(keys, vals)) + f"   {corr:+.2f}")
    rng = np.random.default_rng(0)
    for a in ARMS[1:]:
        for k in ("mae", "first", "last", "l600"):
            d = np.array([S[a][u][k] - S[ARMS[0]][u][k] for u in tools])
            d = d[np.isfinite(d)]
            bs = [np.mean(rng.choice(d, len(d))) for _ in range(4000)]
            print(f"{a} - {ARMS[0]} {k:6}: {np.mean(d):+6.0f} s  95% CI [{np.percentile(bs, 2.5):+.0f}, {np.percentile(bs, 97.5):+.0f}]  better on {int((d < 0).sum())}/{len(d)} tools")
    print("per tool MAE:", {u: [round(S[a][u]["mae"]) for a in ARMS] for u in tools})


if __name__ == "__main__":
    main()
