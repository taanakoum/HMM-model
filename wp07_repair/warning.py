"""Five-minute CTMC warning policy, fitted only to out-of-tool source predictions."""

import json
import numpy as np
import torch
from wp01.acquire import sha, write_json
from wp05.batch import pack
from wp05.fusion import Fusion
from wp05.replay import View
from wp06.train_multimodal_history import ThreeWindowModel, multimodal_events, views
from wp06.multimodal_features import OUT as MM
from wp06.train_real_force import load_dataset
from wp06.run import ROOT
from wp07.nested import OUT as WP07

OUT = ROOT / "artifacts/wp07-repair"
CONFIG = ROOT / "configs/wp07-repair.json"


def risk300(out):
    q = out["q"][..., :-1, :-1]
    return (
        1 - (out["gamma"].unsqueeze(-2) @ torch.matrix_exp(q * 3)).sum((-1, -2))
    ).clamp(0, 1)


def neural_risk300(out):
    return (out["gamma"] * torch.special.ndtr((np.log(3) - out["mu"]) / out["sd"])).sum(
        -1
    )


def issue(risk, threshold):
    return np.asarray(risk) >= threshold


def rates(y, risk, threshold):
    y = np.asarray(y)
    near = y <= 300
    alert = issue(risk, threshold)
    return dict(
        recall=float(alert[near].mean()),
        fpr=float(alert[~near].mean()),
        hits=int((near & alert).sum()),
        positive=int(near.sum()),
        false=int((~near & alert).sum()),
        negative=int((~near).sum()),
        lead_s=float(y[near & alert][0]) if np.any(near & alert) else None,
        brier=float(np.mean((np.asarray(risk) - near) ** 2)),
    )


def threshold(rows):
    y = np.concatenate([r["y"] for r in rows])
    p = np.concatenate([r["risk"] for r in rows])
    pos = np.concatenate(
        [
            (np.array(r["y"]) <= 300) / sum(np.array(r["y"]) <= 300) / len(rows)
            for r in rows
        ]
    )
    neg = np.concatenate(
        [
            (np.array(r["y"]) > 300) / sum(np.array(r["y"]) > 300) / len(rows)
            for r in rows
        ]
    )
    order = np.argsort(-p, kind="stable")
    i = np.r_[p[order][:-1] != p[order][1:], True]
    choices = [(0.0, 0.0, 1.00000001)] + [
        (a, -b, t)
        for a, b, t in zip(
            np.cumsum(pos[order])[i], np.cumsum(neg[order])[i], p[order][i]
        )
        if b <= 0.1 + 1e-12
    ]
    return float(max(choices)[2])


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    result = {}
    for ds in ("nonastreda", "matwi"):
        fold, s, _, labels = load_dataset(ds)
        seq = views(
            multimodal_events(
                ds, s, json.loads((MM / "features/manifest.json").read_bytes())
            ),
            View("physical"),
        )
        runs = json.loads((WP07 / f"{ds}-fits.json").read_bytes())
        records = {}
        for key, run in runs.items():
            proof = run["checkpoints"]["multimodal"]
            path = ROOT / proof["path"]
            assert sha(path) == proof["sha256"]
            ck = torch.load(path, weights_only=True)
            m = ThreeWindowModel(
                Fusion("F0"), ck["basis"], ck["fb"].numpy(), ck["life"], ck["location"]
            )
            m.load_state_dict(ck["weights"])
            m.eval()
            records[key] = {}
            for u in run["query"]:
                assert u not in ck["fit"]
                out = m(m.prepare(pack([seq[u]], m.core.fallback)), True)
                keep = [j for j, p in enumerate(seq[u]) if p.event in labels]
                records[key][u] = dict(
                    neural=neural_risk300(out)[0, keep].tolist(),
                    y=[labels[seq[u][j].event] for j in keep],
                    risk=risk300(out)[0, keep].tolist(),
                    events=[seq[u][j].event for j in keep],
                )
        rows = {}
        policies = []
        secondary = {}
        baseline_rows = {}
        for i, rot in enumerate(fold["inner"]):
            cal = {
                u: records["-".join(map(str, sorted((i, j))))][u]
                for j, r in enumerate(fold["inner"])
                if j != i
                for u in r["validation"]
            }
            assert set(cal) == set(rot["train"])
            t = threshold(list(cal.values()))
            nt = threshold([dict(y=r["y"], risk=r["neural"]) for r in cal.values()])
            from wp06.lifetime_readout import fit

            elapsed_data = {
                u: np.array(
                    [
                        (tau, 300.0, labels[e])
                        for e, tau in zip(s[u].ids, s[u].tau)
                        if e in labels
                    ]
                )
                for u in s
            }

            def elapsed_risks(train, query):
                lifetime = fit({u: elapsed_data[u] for u in train}, False)
                return {
                    u: dict(
                        y=elapsed_data[u][:, 2],
                        risk=lifetime.pit(elapsed_data[u][:, 0], 300.0, 300.0),
                    )
                    for u in query
                }

            cal_elapsed = {}
            for j, r in enumerate(fold["inner"]):
                if j != i:
                    excl = set(rot["validation"] + r["validation"])
                    cal_elapsed.update(
                        elapsed_risks(sorted(set(s) - excl), r["validation"])
                    )
            et = threshold(list(cal_elapsed.values()))
            ep = elapsed_risks(rot["train"], rot["validation"])
            policies.append(
                dict(
                    threshold=t,
                    neural_threshold=nt,
                    elapsed_threshold=et,
                    calibration=list(cal),
                    query=rot["validation"],
                    checkpoint=runs[str(i)]["checkpoints"]["multimodal"],
                )
            )
            for u in rot["validation"]:
                v = records[str(i)][u]
                secondary[u] = rates(v["y"], v["neural"], nt)
                baseline_rows[u] = rates(ep[u]["y"], ep[u]["risk"], et)
                rows[u] = {**v, **rates(v["y"], v["risk"], t)}
        recall, fpr = [
            np.mean([r[k] for r in rows.values()]) for k in ("recall", "fpr")
        ]
        result[ds] = dict(
            neural=secondary,
            elapsed=baseline_rows,
            policies=policies,
            rows=rows,
            recall=recall,
            fpr=fpr,
            gate=bool(recall >= 0.5 and fpr <= 0.1),
        )
        print(ds, recall, fpr, flush=True)
    write_json(
        OUT / "warning.json",
        dict(protocol=sha(CONFIG), datasets=result, support=[], outer_unlock=False),
    )


if __name__ == "__main__":
    main()
