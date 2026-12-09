"""LoRA-fine-tuned DINOv2 flank-wear sensor (IT-004): a SEPARATE model; the main WP09 model keeps its frozen encoders.

Owner's approval 2026-12-07 for fine-tuning the image encoder in this sensor. The pinned DINOv2-S checkpoint
(wp09.paths.hub_snapshot, checksum-verified) gets rank-r LoRA adapters on the attention query and value projections
(plain PyTorch, no new dependency); the base weights stay frozen. A head on [CLS, mean patch] regresses the raw
measured flank wear (um / 100) of each tool photo, preprocessed exactly as the pipeline does
(wp04.encoders.image_transform, no ROI: centre crop).

Scopes match the neural fits (wp09.train.roles_split): an inner fit trains on its fit tools' graded photos and
early-stops on its monitor tool; the refit trains on all outer-training tools for the median inner best epoch. The
validation/test tools' photos are only ever predicted. Outputs per (dataset, fold, role):
  artifacts/wp09/wear_sensor/<ds>/fold<k>/<role>.json  {pass-end event_id: estimated wear um} for every tool
and the sensor-informed first passage (wp09.inspection with the predicted tools' readings replaced by the sensor's
estimates, reading noise inflated by the sensor's monitor error) in artifacts/wp09/inspection/sensor/.
That forecast is label-free at test time (photos in, wear out) and reported separately.

Since IT-007 the sensor is trained INSIDE every A1rw fit (wp09.train.maybe_run_sensor, same dataset/fold/role and
scopes), so both slurm/run_all.sh and the RCA loop's run chain include it; the collect step builds the
sensor-informed forecasts from the outputs. The standalone command stays for reruns:

    python -B -m wp09.wear_sensor run [--datasets nonastreda] [--folds 0 1 2 3 4] [--max-epochs 30]
    python -B -m wp09.wear_sensor forecasts      # collect step
    python -B -m wp09.inspection summary --mode sensor
"""

import argparse
import math
import os
import time

import numpy as np
import torch
from torch import nn

from wp01.acquire import sha, write_json
from wp02.data import CLOCK, ROOT, Release

from . import inspection, paths

OUT = ROOT / "artifacts/wp09/wear_sensor"
ROLES = ("inner0", "inner1", "inner2", "inner3", "refit")
CFG = dict(rank=8, alpha=16.0, lr_lora=1e-4, lr_head=1e-3, weight_decay=0.01, batch=16, max_epochs=30, patience=5,
           jitter_px=8, seed=0, increment=1.0)
# IT-004: weight of the within-tool increment term. Each photo is paired with a random photo of the same tool and the
# predicted wear difference is fitted to the measured difference, which cancels per-tool appearance offsets and
# teaches the wear rate (held-out slope ratios of the level-only sensor ranged -3.5..+4.2 over the first 1500 s).
TARGETS = ("q_proj", "v_proj", "query", "value")  # attention query/value projections across transformers versions


class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) * B A x, with W, b frozen; B starts at zero so the wrapped layer is exact at init."""

    def __init__(self, base: nn.Linear, rank, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


def add_lora(model, rank, alpha):
    """Wrap every attention query/value Linear inside the encoder layers; returns the wrapped names."""
    model.requires_grad_(False)
    hits = []
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and child_name in TARGETS and ".layer." in f".{full}":
                setattr(mod, child_name, LoRALinear(child, rank, alpha))
                hits.append(full)
    if not hits:
        raise RuntimeError("no attention query/value projections found to adapt (unexpected DINOv2 layout)")
    return hits


class Sensor(nn.Module):
    def __init__(self, backbone, rank=CFG["rank"], alpha=CFG["alpha"]):
        super().__init__()
        self.backbone = backbone
        self.wrapped = add_lora(backbone, rank, alpha)
        d = backbone.config.hidden_size
        self.head = nn.Linear(2 * d, 1)

    def forward(self, pixels):
        h = self.backbone(pixel_values=pixels).last_hidden_state
        return self.head(torch.cat((h[:, 0], h[:, 1:].mean(1)), -1)).squeeze(-1)

    def trainable_state(self):
        """Only what fine-tuning changes: LoRA factors and the head (the frozen base is the pinned checkpoint)."""
        return {k: v.detach().clone() for k, v in self.state_dict().items()
                if k.endswith((".A", ".B")) or k.startswith("head.")}


def load_backbone():
    from transformers import AutoModel

    model, info = AutoModel.from_pretrained(str(paths.hub_snapshot("image")), local_files_only=True,
                                            output_loading_info=True, dtype=torch.float32, attn_implementation="eager")
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs", "unexpected_keys")):
        raise ValueError(f"Incompatible image weights: {info}")
    return model


def photos(ds):
    """{tool: [(pass-end event_id, photo path, photo sha256)]} from the inputs in force (inspection events)."""
    events = Release().read(f"{ds}/{CLOCK[ds]}/inputs.json")
    raw = paths.raw_root() / ("raw/nonastreda" if ds == "nonastreda" else "extracted/matwi")
    out = {}
    for e in events:
        if e["kind"] == "inspection" and e["source_id"]:
            out.setdefault(e["tool"], []).append((e["event_id"].split("/")[0] + "/end", raw / e["source_id"], e["source_hash"]))
    return out


def pixels_of(items):
    from PIL import Image

    from wp04.encoders import image_transform

    xs = []
    for _, p, digest in items:
        if sha(p) != digest:
            raise ValueError(f"photo {p} differs from its release hash")
        with Image.open(p) as im:
            xs.append(image_transform(im, None)[0])
    return torch.stack(xs)


def jitter(x, px, gen):
    """Small random translation (reflect padding) and brightness/contrast change: wear stays where it is."""
    b = x.shape[0]
    px = max(0, min(px, x.shape[2] // 4, x.shape[3] // 4))  # never more than a quarter of the image
    pad = torch.nn.functional.pad(x, (px, px, px, px), mode="reflect") if px else x
    out = torch.empty_like(x)
    for i in range(b):
        dx, dy = (int(v) for v in torch.randint(0, 2 * px + 1, (2,), generator=gen))
        out[i] = pad[i, :, dy:dy + x.shape[2], dx:dx + x.shape[3]]
    scale = 1 + 0.1 * (torch.rand(b, 1, 1, 1, generator=gen) - 0.5)
    shift = 0.1 * (torch.rand(b, 1, 1, 1, generator=gen) - 0.5)
    return out * scale + shift


@torch.no_grad()
def predict(model, x, dev, bs=32):
    model.eval()
    return torch.cat([model(x[i:i + bs].to(dev)).cpu() for i in range(0, len(x), bs)]) * 100


def partners(groups, idx, gen):
    """IT-004: for each index in idx, a random index of another photo of the same group (tool); itself if alone."""
    out = []
    for i in idx.tolist():
        same = (groups == groups[i]).nonzero().flatten()
        same = same[same != i]
        out.append(int(same[torch.randint(len(same), (1,), generator=gen)]) if len(same) else i)
    return torch.tensor(out, dtype=torch.long)


def train_sensor(x_fit, y_fit, w_fit, x_mon, y_mon, dev, max_epochs, fixed_epochs=None, log=print, backbone=None,
                 groups=None):
    """Tool-balanced Huber regression of wear/100; early stopping on the monitor MAE unless fixed_epochs.
    With groups (the tool of each fit photo) and CFG increment > 0, adds the within-tool increment term (IT-004)."""
    torch.manual_seed(CFG["seed"])
    gen = torch.Generator().manual_seed(CFG["seed"])
    model = Sensor(backbone if backbone is not None else load_backbone()).to(dev)
    model.head.bias.data[0] = float(np.average(y_fit.numpy(), weights=w_fit.numpy()))
    lora = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head")]
    opt = torch.optim.AdamW([dict(params=lora, lr=CFG["lr_lora"]),
                             dict(params=model.head.parameters(), lr=CFG["lr_head"])], weight_decay=CFG["weight_decay"])
    epochs = fixed_epochs or max_epochs
    best, best_state, best_epoch, since, curve = math.inf, None, 0, 0, []
    for ep in range(epochs):
        model.train()
        order = torch.multinomial(w_fit, len(w_fit), replacement=True, generator=gen)  # tool-balanced resampling
        losses = []
        for i in range(0, len(order), CFG["batch"]):
            idx = order[i:i + CFG["batch"]]
            xb = jitter(x_fit[idx], CFG["jitter_px"], gen).to(dev)
            z = model(xb)
            loss = torch.nn.functional.huber_loss(z, y_fit[idx].to(dev))
            if groups is not None and CFG["increment"] > 0:
                jdx = partners(groups, idx, gen)
                zj = model(jitter(x_fit[jdx], CFG["jitter_px"], gen).to(dev))
                loss = loss + CFG["increment"] * torch.nn.functional.huber_loss(z - zj, (y_fit[idx] - y_fit[jdx]).to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        rec = dict(epoch=ep + 1, train=float(np.mean(losses)))
        if fixed_epochs is None and x_mon is not None and len(x_mon):
            mae = float((predict(model, x_mon, dev) - y_mon * 100).abs().mean())
            rec["monitor_mae_um"] = mae
            if mae < best - 1e-9:
                best, best_epoch, since, best_state = mae, ep + 1, 0, model.trainable_state()
            else:
                since += 1
        curve.append(rec)
        log(f"    epoch {ep + 1}/{epochs}: train {rec['train']:.4f}"
            + (f", monitor MAE {rec['monitor_mae_um']:.1f} um" if "monitor_mae_um" in rec else ""))
        if fixed_epochs is None and since >= CFG["patience"]:
            break
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    return model, (best_epoch if best_state is not None else epochs), best, curve


def role_scopes(ds, k, role):
    from .train import roles_split

    fold = Release().read(f"{ds}/folds.json")[k]
    if role == "refit":
        return sorted(fold["train"]), [], sorted(fold["test"])
    sp = roles_split(ds, k, fold, role)
    return sp["fit"], sp["monitor"], sp["predict"]


def labelled(tools, pics, readings):
    pairs = [(it, u) for u in tools for it in pics.get(u, []) if it[0] in readings.get(u, {})]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def run_role(ds, k, role, readings, pics, dev, max_epochs, fixed_epochs=None, log=print, backbone=None):
    fit, monitor, predict_tools = role_scopes(ds, k, role)
    fit_items, fit_tools = labelled(fit, pics, readings)  # training targets: FIT tools only
    counts = {u: fit_tools.count(u) for u in set(fit_tools)}
    tool_index = {u: i for i, u in enumerate(sorted(counts))}
    groups = torch.tensor([tool_index[u] for u in fit_tools], dtype=torch.long)  # IT-004: increment pairs
    w = torch.tensor([1.0 / counts[u] for u in fit_tools])
    y = torch.tensor([readings[u][it[0]] / 100 for it, u in zip(fit_items, fit_tools)], dtype=torch.float32)
    mon_items, mon_tools = labelled(monitor, pics, readings)  # early stopping only (as the neural monitor)
    x_mon = pixels_of(mon_items) if mon_items else None
    y_mon = torch.tensor([readings[u][it[0]] / 100 for it, u in zip(mon_items, mon_tools)]) if mon_items else None
    t0 = time.monotonic()
    log(f"  {ds} fold {k} {role}: {len(fit_items)} fit photos ({len(counts)} tools), {len(mon_items)} monitor photos")
    model, best_epoch, mon_mae, curve = train_sensor(pixels_of(fit_items), y, w, x_mon, y_mon, dev, max_epochs,
                                                     fixed_epochs, log, backbone, groups=groups)
    estimates, errors = {}, {}
    for u in sorted(set(fit) | set(monitor) | set(predict_tools)):
        items = pics.get(u, [])
        if not items:
            continue
        est = predict(model, pixels_of(items), dev).numpy()
        estimates[u] = {it[0]: float(v) for it, v in zip(items, est)}
        truth = [(estimates[u][e], readings[u][e]) for e in estimates[u] if e in readings.get(u, {})]
        if truth and u in predict_tools and role != "refit":  # inner validation tools only (never the outer test)
            errors[u] = dict(mae_um=float(np.mean([abs(a - b) for a, b in truth])),
                             bias_um=float(np.mean([a - b for a, b in truth])))
    out = dict(dataset=ds, fold=k, role=role, fit_scope=fit, monitor_scope=monitor, predict_scope=predict_tools,
               best_epoch=best_epoch, monitor_mae_um=None if not math.isfinite(mon_mae) else mon_mae, curve=curve,
               lora=dict(rank=CFG["rank"], alpha=CFG["alpha"], wrapped=len(model.wrapped)), estimates=estimates,
               validation_errors=errors, wall_s=time.monotonic() - t0, device=str(dev))
    dest = OUT / ds / f"fold{k}" / f"{role}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_json(dest, out)
    return out


def device():
    want = os.environ.get("P14_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want if (want != "cuda" or torch.cuda.is_available()) else "cpu")


def sensor_forecasts(ds, k, results, readings):
    """Sensor-informed first passage for each role: predicted tools' readings = the sensor's photo estimates; the
    reading noise is widened by the sensor's error (inner: its monitor MAE; refit: the fold's mean inner monitor
    MAE), converted from MAE to SD with sqrt(pi/2) (Gaussian errors)."""
    mon = [r["monitor_mae_um"] for r in results if r["role"] != "refit" and r["monitor_mae_um"] is not None]
    for r in results:
        err = r["monitor_mae_um"] if r["role"] != "refit" else (float(np.mean(mon)) if mon else None)
        pred = {u: r["estimates"].get(u, {}) for u in r["predict_scope"]}
        inspection.run(ds, k, r["role"], readings=readings, mode="sensor", predict_readings=pred,
                       extra_noise_um=err * math.sqrt(math.pi / 2) if err is not None else None)


def refit_epochs(ds, k):
    """Median best epoch of the fold's inner sensors (as the neural refit uses the median inner best epoch)."""
    import json

    eps = [json.loads(f.read_bytes())["best_epoch"] for f in sorted((OUT / ds / f"fold{k}").glob("inner*.json"))]
    return max(int(np.median(eps)), 1) if eps else CFG["max_epochs"]


def forecasts_from_outputs(datasets=None, log=print):
    """Sensor-informed first passage for every (dataset, fold) whose sensor outputs exist (IT-007: the sensors are
    trained inside the A1rw fits; this runs in the collect step)."""
    import json

    for ds in datasets or paths.run_datasets():
        readings = paths.wear_readings(ds)
        if not readings:
            continue
        for d in sorted((OUT / ds).glob("fold*")):
            results = [json.loads(f.read_bytes()) for f in sorted(d.glob("*.json"))]
            if results:
                sensor_forecasts(ds, int(d.name[4:]), results, readings)
                log(f"sensor forecasts {ds} {d.name}: {len(results)} roles")


def run(ds, folds, max_epochs, log=print):
    readings = paths.wear_readings(ds)
    if not readings:
        log(f"{ds}: no wear readings configured; skipped")
        return
    pics, dev = photos(ds), device()
    for k in folds:
        inner = [run_role(ds, k, role, readings, pics, dev, max_epochs, log=log) for role in ROLES[:4]]
        epochs = max(int(np.median([r["best_epoch"] for r in inner])), 1)
        refit = run_role(ds, k, "refit", readings, pics, dev, max_epochs, fixed_epochs=epochs, log=log)
        sensor_forecasts(ds, k, inner + [refit], readings)
        log(f"  {ds} fold {k}: sensor done (refit {epochs} epochs)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--datasets", nargs="+", default=None)
    r.add_argument("--folds", nargs="+", type=int, default=None)
    r.add_argument("--max-epochs", type=int, default=CFG["max_epochs"])
    f = sub.add_parser("forecasts")
    f.add_argument("--datasets", nargs="+", default=None)
    a = ap.parse_args()
    if a.cmd == "forecasts":
        forecasts_from_outputs(a.datasets, log=lambda s: print(s, flush=True))
        return
    for ds in a.datasets or paths.run_datasets():
        folds = a.folds if a.folds is not None else list(range(len(Release().read(f"{ds}/folds.json"))))
        run(ds, folds, a.max_epochs, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
