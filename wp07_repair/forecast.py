"""Reproduce a held-development prefix and its calibrated diagnostic probabilities without labels."""

import argparse, json
import numpy as np
import torch
from wp01.acquire import sha
from wp02.data import CLOCK, Release, load_series
from wp05.batch import pack
from wp05.fusion import Fusion
from wp05.replay import View, replay
from wp06.model import Integrated
from wp06.real_development import CACHE
from .inputs import Conditions, events_for
from .train import SETTINGS, CFG
from .guard import verify, ROOT
from .warning import OUT, neural_risk300, risk300, issue


@torch.no_grad()
def forecast(ds, u, passes, arch="A2", ablation="both", prefix=False):
    folds = Release().read(ds + "/folds.json")[0]["inner"]
    (i,) = [i for i, r in enumerate(folds) if u in r["validation"]]
    tag = f"{arch}-{ablation}" + ("-prefix" if prefix else "")
    path = OUT / "verified-fits" / ds / tag / f"{i}.pt"
    if sha(path) != path.with_suffix(".sha256").read_text(encoding="ascii"):
        raise ValueError("Changed weights")
    ck = torch.load(path, weights_only=True)
    if (
        ck.get("execution_lock") != verify()
        or ck.get("prefix_protocol") != (sha(ROOT / "configs/wp07-repair-prefix.json") if prefix else None)
        or ck["protocol"] != sha(CFG)
        or ck["architecture"] != arch
        or ck["ablation"] != ablation
        or u not in ck["query"]
        or u in ck["fit"] + ck["monitor"] + ck["calibration"]
    ):
        raise ValueError("Incompatible fitted scope")
    if ck["input_hashes"][u] != sha(OUT / "features" / f"{ds}-{u}.npz"):
        raise ValueError("Changed feature cache")
    folder = CACHE / ds
    if (
        sha(folder / f"{u}.npz")
        != json.loads((folder / "manifest.json").read_bytes())["sha256"][u]
    ):
        raise ValueError("Changed descriptors")
    s = load_series(folder, [u])
    if not 1 <= passes <= len(s[u].ids):
        raise ValueError("Pass outside lifecycle")
    es = events_for(ds, s, through_event=str(s[u].ids[passes - 1]))[u]
    ps, _ = replay(es, View("physical"))
    b = pack([ps], ck["fb"].numpy())
    if ablation not in ("quality", "both"):
        b["quality"].fill_(torch.nan)
    if ablation in ("context", "both"):
        cond = Conditions([np.full(6, np.nan)])
        cond.load_state_dict(ck["condition"])
        b["c_event"] = cond([s[u].context])[:, None].expand(1, len(ps), 16)
        b["c_interval"] = b["c_event"]
    fusion_name, regimes = SETTINGS["arms"][arch]
    core = Integrated(
        ck["life"],
        ck["fb"].numpy(),
        fusion_name,
        regimes,
        source_components=(Fusion(fusion_name), ck["basis"]),
    )
    core.load_state_dict(ck["weights"])
    core.eval()
    out = core.forward_sequence(b)
    probabilities = dict(
        ctmc=float(risk300(out)[0, -1]), neural=float(neural_risk300(out)[0, -1])
    )
    return dict(
        tool=u,
        event=ps[-1].event,
        mean_s=float(out["mean"][0, -1]),
        horizon_s=300,
        probabilities=probabilities,
        thresholds=ck["thresholds"],
        diagnostic_alerts={
            k: bool(issue(p, ck["thresholds"][k])) for k, p in probabilities.items()
        },
        operational_use=False,
        support=[],
        scope="source development only",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=list(CLOCK))
    p.add_argument("tool")
    p.add_argument("passes", type=int)
    p.add_argument("--prefix-loss", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    print(
        json.dumps(
            forecast(a.dataset, a.tool, a.passes, prefix=a.prefix_loss), indent=2
        )
    )
