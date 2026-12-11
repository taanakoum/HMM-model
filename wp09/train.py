"""One WP09 fit: (dataset, outer fold, architecture, seed, role in {inner0..3, refit}).

Adapted from the reviewed wp07_repair.train.run with three registered changes (configs/wp09.json):
contract phase ceilings with per-phase early stopping on a monitor tool (inner roles), refit at the
median inner best epochs (refit role), and sealed test-tool forecasts (refit role, no labels).
"""

import argparse
import copy
import hashlib
import json
import math
import os
import time

import numpy as np
import torch

from wp01.acquire import sha, write_json
from wp02.data import CLOCK, ROOT, Release, load_series
from wp02.features import fallback_reference
from wp05.fusion import distribution, losses
from wp05.observation import fit_map
from wp05.pilot import criterion, suites
from wp05.replay import View, replay, training_view
from wp06.model import Integrated, objective, quantiles
from . import paths
from .reference import RefFusion, fallback as embedding_fallback, make_fusion, pack_for

CONFIG = ROOT / "configs/wp09.json"
P = json.loads(CONFIG.read_bytes())
OUT = ROOT / "artifacts/wp09/fits"
ROLES = ("inner0", "inner1", "inner2", "inner3", "refit")


def arch_spec(arch):
    """(fusion arm, regimes, options) of a registered architecture; options may restrict datasets."""
    v = P["architectures"][arch]
    return v[0], v[1], (v[2] if len(v) > 2 else {})


def condition_hidden(seed, epoch, tool, p):
    """A1c: deterministic per (seed, epoch, tool) draw; True hides the tool's conditions this epoch."""
    if p <= 0:
        return False
    key = int(hashlib.sha256(f"wp09-condition-dropout|{tool}".encode()).hexdigest()[:8], 16)
    return bool(np.random.default_rng([seed, epoch, key]).random() < p)


UNKNOWN_CONTEXT = np.array([np.nan, np.nan, np.nan, 0.0, 0.0, 1.0])  # speed, feed, depth unknown; material unknown


def run_device():
    """Training device: P14_DEVICE (cuda on GPU nodes), cpu by default."""
    dev = torch.device(os.environ.get("P14_DEVICE", "cpu"))
    if dev.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # must precede the first cuBLAS call
        if not torch.cuda.is_available():
            raise RuntimeError("P14_DEVICE=cuda but no CUDA device is visible")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    return dev


def to_device(b, dev):
    return {k: (to_device(v, dev) if isinstance(v, dict) else v.to(dev)) for k, v in b.items()}


def device_conditions(source):
    """wp07_repair.inputs.Conditions whose forward builds its inputs on the module's device."""
    from wp07_repair.inputs import Conditions

    class DeviceConditions(Conditions):
        def forward(self, values):
            raw = torch.as_tensor(np.stack(values), dtype=self.avg.dtype, device=self.avg.device)
            x = raw[:, :3]
            known = x.isfinite() & self.fitted
            z = torch.where(known, (x - self.avg) / self.sd, 0)
            ids = torch.where(raw[:, 3] > 0, 0, torch.where(raw[:, 4] > 0, 1, torch.where(raw[:, 5] > 0, 3, 2)))
            return self.project(torch.cat([z, known, self.material(ids)], 1))

    return DeviceConditions(source)


def digest(values):
    return hashlib.sha256(json.dumps(sorted(values)).encode()).hexdigest()


def task_id(ds, k, arch, seed, role):
    return f"{ds}/fold{k}/{arch}/seed{seed}/{role}"


def result_path(ds, k, arch, seed, role):
    return OUT / ds / f"fold{k}" / arch / f"seed{seed}" / f"{role}.json"


def check_freeze():
    """Refuse to run unless code, protocol and feature caches match the frozen record."""
    if not paths.FREEZE.exists():
        raise RuntimeError("configs/wp09-freeze.json missing: run python -B -m wp09.freeze")
    f = json.loads(paths.FREEZE.read_bytes())
    bad = [p for p, h in f["code_sha256"].items() if sha(ROOT / p) != h]
    bad += [p for p, h in f["artifact_sha256"].items() if sha(ROOT / p) != h]
    if bad:
        raise RuntimeError(f"Frozen files changed: {bad[:5]}")
    return sha(paths.FREEZE)


def load_outer(ds, k):
    """Series for all tools of fold k; targets and endpoints of outer-training tools ONLY."""
    rel = Release()
    fold = rel.read(f"{ds}/folds.json")[k]
    cache = paths.descriptor_cache() / ds
    manifest = json.loads((cache / "manifest.json").read_bytes())
    units = fold["train"] + fold["test"]
    for u in units:
        if sha(cache / f"{u}.npz") != manifest["sha256"][u]:
            raise ValueError(f"Changed descriptor cache {ds} {u}")
    series = load_series(cache, units)
    # the descriptor cache must have been built from the inputs in force (release or release_overlay, IT-001)
    events = rel.read(f"{ds}/{CLOCK[ds]}/inputs.json")
    for u in units:
        want = [e["event_id"] for e in events if e["tool"] == u and e["kind"] != "inspection"]
        if [str(e) for e in series[u].ids] != want:
            raise ValueError(f"Descriptor cache {ds} {u} was built from other inputs than the ones in force "
                             f"({len(series[u].ids)} vs {len(want)} events): re-extract (python -B -m wp09.extract)")
    raw = rel.read(f"{ds}/{CLOCK[ds]}/targets.json")
    train = set(fold["train"])
    tails = {r["tool"]: r for r in raw["tails"] if r["tool"] in train}
    ids = {str(e) for u in train for e in series[u].ids}
    labels = {r["event_id"]: r["rul_s"] for r in raw["landmarks"] if r["event_id"] in ids and r["rul_valid"]}
    del raw
    if set(tails) != train or any(t["endpoint_kind"] != "exact" for t in tails.values()):
        raise ValueError("Expected exact endpoints for every outer-training tool")
    return fold, series, tails, labels


def roles_split(ds, k, fold, role):
    if role == "refit":
        return dict(fit=sorted(fold["train"]), monitor=[], predict=sorted(fold["test"]),
                    sealed=bool(P.get("seal_test", True)))
    r = int(role[-1])
    val = sorted(fold["inner"][r]["validation"])
    rest = sorted(set(fold["train"]) - set(val))
    monitor = min(rest, key=lambda u: hashlib.sha256(f"wp09-monitor|{ds}|{k}|{r}|{u}".encode()).digest())
    return dict(fit=sorted(set(rest) - {monitor}), monitor=[monitor], predict=val, sealed=False)


def optimizer(modules, steps):
    groups = []
    for module, lr in modules:
        for name, p in module.named_parameters():
            if p.requires_grad:
                groups.append(dict(params=[p], lr=lr, weight_decay=0.01 if p.ndim >= 2 and "norm" not in name
                                   and "rate" not in name else 0.0))
    opt = torch.optim.AdamW(groups)
    warm = max(1, math.ceil(P["warmup_fraction"] * steps))

    def factor(i):
        return (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, steps - warm)))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


def update(opt, sched, v, named=None, diag=None):
    """One step with gradient clipping at norm 1. With `named` [(name, params)], appends the pre-clip
    gradient norm of every module group and of all parameters to `diag` (vanishing/exploding check)."""
    opt.zero_grad(set_to_none=True)
    v.backward()
    rec = {}
    if named:
        for name, params in named:
            gs = [q.grad.detach().double().square().sum() for q in params if q.grad is not None]
            rec[name] = float(torch.stack(gs).sum().sqrt()) if gs else 0.0
    total = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1,
                                           error_if_nonfinite=True)
    if diag is not None:
        diag.append(dict(rec, total=float(total)))
    opt.step()
    sched.step()
    return float(v.detach())


def trace(tid, msg):
    """One timestamped line in the fit's log (artifacts/wp09/jobs/logs/<task>.log on Ruche)."""
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {tid} | {msg}", flush=True)


def check_forecast(rec, where):
    """Fail loudly on an invalid forecast: non-finite or non-positive values, crossed quantiles, or predictive
    weights that do not sum to 1 (contract: invalid numbers stop the run, they are never scored)."""
    a = {k: np.asarray(rec[k], float) for k in ("mean", "passage", "lo", "median", "hi")}
    if any(len(v) != len(rec["events"]) for v in a.values()):
        raise AssertionError(f"{where}: forecast lengths differ from the {len(rec['events'])} query events")
    for k, v in a.items():
        if not np.isfinite(v).all():
            raise ArithmeticError(f"{where}: non-finite {k} forecast")
    if (a["mean"] <= 0).any() or (a["lo"] <= 0).any() or (a["passage"] < 0).any():
        raise ArithmeticError(f"{where}: non-positive RUL forecast")
    tol = 1e-6
    if (a["lo"] > a["median"] * (1 + tol)).any() or (a["median"] > a["hi"] * (1 + tol)).any():
        raise ArithmeticError(f"{where}: crossed quantiles (lo <= median <= hi violated)")
    if "gamma" in rec and len(rec["gamma"]):
        s = np.asarray(rec["gamma"], float).sum(-1)
        if not np.allclose(s, 1.0, atol=1e-6):
            raise ArithmeticError(f"{where}: predictive weights sum to {s.min():.6g}..{s.max():.6g}, not 1")


# modules that receive gradients in each phase (others are frozen, so a zero norm there is expected)
TRAINED_IN = {"fusion": ("fusion", "condition"), "hmm": ("hmm",), "expert": ("trunk", "heads"),
              "joint": ("hmm", "trunk", "heads")}
WARN = dict(vanishing_grad=1e-8, overfit_rise=0.2, generalization_ratio=2.0, flat_forecast=0.02, collapse=0.99)


@torch.no_grad()
def fit_diagnostics(core, batch, get, train_tools, labels, predictions, life, warn, tid):
    """Per-fit health record, read by wp09.diagnose after the run. Natural views only.

    generalization: equal-tool MAE on the fit/monitor tools (their own training labels) versus the
        prediction tools (labels attached after training: inner validation tools, unsealed test tools), with
        the elapsed-life control on both. A large ratio means the fit memorised its training tools.
    fusion: how often each modality is fresh, how often 2+ are fresh together, how often F1's interaction
        fires, and the gate weight each modality receives when it competes.
    hmm: per prediction tool, whether the posterior stage advances with time or collapses into one state.
    reference (A1r): share of fresh readings using the fallback, a partial or a frozen own reference."""
    nat = View("physical")
    cfg = core.hmm.config
    gen = {"train_tools": {}, "predict_tools": {}}
    fresh_n, active_n, multi_n, cross_n = np.zeros(3), 0, 0, 0
    w_sum, w_n = np.zeros(3), np.zeros(3)
    ref = np.zeros((3, 3))
    for u in train_tools:
        tr = get(u, nat)
        b = batch([u], [tr])
        o = core.forward_sequence(b)
        f = core.fusion(b, b["c_event"])
        i = [j for j, p in enumerate(tr) if p.query and (labels.get(p.event) or 0) > 0]
        if i:
            y = np.array([labels[tr[j].event] for j in i])
            tau = np.array([tr[j].time for j in i])
            m = o["mean"][0, i].double().cpu().numpy()
            gen["train_tools"][u] = dict(mae_s=float(np.mean(abs(m - y))), n=len(i),
                                         elapsed_mae_s=float(np.mean(abs(np.maximum(0.0, life - tau) - y))))
        fresh = f["fresh"][0].cpu().numpy()
        active = f["active"][0].cpu().numpy()
        weights = f["weights"][0].double().cpu().numpy()
        multi = fresh.sum(-1) >= 2
        active_n += int(active.sum())
        fresh_n += fresh[active].sum(0)
        multi_n += int(multi.sum())
        cross_n += int(f["cross"][0].cpu().numpy().sum())  # events where F1 cross-attention actually ran
        w_sum += np.where(fresh[multi], weights[multi], 0.0).sum(0)
        w_n += fresh[multi].sum(0)
        if "ref" in b:
            st = b["ref"]["status"][0].cpu().numpy()
            for m_ in range(3):
                ref[m_] += np.bincount(st[fresh[:, m_], m_], minlength=3)[:3]
    names = ("force", "image", "text")
    fusion = dict(active_events=active_n, multi_fresh_events=multi_n, f1_interaction_events=cross_n,
                  fresh_share={n: float(fresh_n[i] / max(active_n, 1)) for i, n in enumerate(names)},
                  gate_weight_when_competing={n: (float(w_sum[i] / w_n[i]) if w_n[i] else None)
                                              for i, n in enumerate(names)})
    for i, n in enumerate(names):
        if fresh_n[i] == 0:
            warn(f"fusion: modality {n} is never present in the training tools' natural views")
    hmm = {}
    for u, views in predictions.items():
        p = views["physical/natural"]
        mean = np.asarray(p["mean"], float)
        if "y" in p:
            keep = [i for i, y in enumerate(p["y"]) if y is not None and y > 0]
            if keep:
                y = np.array([p["y"][i] for i in keep])
                tau = np.array([p["tau_s"][i] for i in keep])
                gen["predict_tools"][u] = dict(mae_s=float(np.mean(abs(mean[keep] - y))), n=len(keep),
                                               elapsed_mae_s=float(np.mean(abs(np.maximum(0.0, life - tau) - y))))
        if len(mean) >= 3 and float(np.std(mean) / np.mean(mean)) < WARN["flat_forecast"]:
            warn(f"forecast: tool {u} gets a nearly constant RUL forecast (sd/mean {np.std(mean) / np.mean(mean):.3f})")
        g = np.asarray(p.get("gamma", []), float)
        if g.size:
            stage_p = g.reshape(len(g), cfg.stages, cfg.regimes).sum(-1)
            stage = stage_p @ np.arange(cfg.stages)
            tau = np.asarray(p["tau_s"], float)
            corr = float(np.corrcoef(stage, tau)[0, 1]) if len(stage) >= 3 and stage.std() > 1e-9 else None
            top = float(np.mean(g.max(-1)))
            hmm[u] = dict(stage_first=float(stage[0]), stage_last=float(stage[-1]), stage_time_corr=corr,
                          mean_top_state_prob=top)
            if top > WARN["collapse"] and np.ptp(stage) < 0.1:
                warn(f"hmm: tool {u} stays in one state (mean top probability {top:.3f}): emissions carry no evidence")
            elif corr is not None and corr < 0:
                warn(f"hmm: tool {u} posterior stage moves backwards in time (corr {corr:.2f})")

    def tool_mean(d, key):
        return float(np.mean([v[key] for v in d.values()])) if d else None

    summary = {side: dict(mae_s=tool_mean(d, "mae_s"), elapsed_mae_s=tool_mean(d, "elapsed_mae_s"), tools=len(d))
               for side, d in gen.items()}
    a, b_ = summary["train_tools"]["mae_s"], summary["predict_tools"]["mae_s"]
    summary["generalization_ratio"] = float(b_ / a) if a and b_ is not None else None
    if summary["generalization_ratio"] and summary["generalization_ratio"] > WARN["generalization_ratio"]:
        warn(f"generalization: prediction-tool MAE {b_:.0f} s is {summary['generalization_ratio']:.1f}x the "
             f"training-tool MAE {a:.0f} s (memorising the training tools)")
    trace(tid, f"diagnostics: training-tool MAE {a if a is None else round(a)} s, prediction-tool MAE "
               f"{b_ if b_ is None else round(b_)} s (elapsed control {summary['predict_tools']['elapsed_mae_s']}), "
               f"fresh share {fusion['fresh_share']}, F1 interaction on {cross_n}/{active_n} events")
    out = dict(generalization=dict(summary, per_tool=gen), fusion=fusion, hmm=hmm)
    if ref.any():
        out["reference"] = {n: dict(zip(("fallback", "partial", "frozen"), (ref[i] / max(ref[i].sum(), 1)).tolist()))
                            for i, n in enumerate(names)}
    return out


def maybe_run_sensor(ds, k, role, dev, options, warn, log=print):
    """IT-007: train the LoRA wear sensor (wp09.wear_sensor, a separate model) for this fit's own (dataset, fold, role)
    and scopes when the architecture asks for it (A1rw: options wear_sensor). Runs after the fit's forecasts, so it
    cannot change them; skipped on CPU unless P14_SENSOR_CPU=1 (LoRA training is GPU work); never fatal to the fit.
    The refit sensor trains for the median inner sensor epoch. Returns a summary stored in the fit result."""
    if not options.get("wear_sensor"):
        return None
    if dev.type != "cuda" and os.environ.get("P14_SENSOR_CPU") != "1":
        return dict(skipped="cpu device (set P14_SENSOR_CPU=1 to train the sensor on CPU)")
    from . import wear_sensor as WS

    readings = paths.wear_readings(ds)
    if not readings:
        return dict(skipped="no wear readings configured")
    try:
        pics = WS.photos(ds)
        fit_tools, _, _ = WS.role_scopes(ds, k, role)
        if not any(pics.get(u) for u in fit_tools):
            return dict(skipped="no tool photos for the fit tools")
        fixed = WS.refit_epochs(ds, k) if role == "refit" else None
        r = WS.run_role(ds, k, role, readings, pics, dev, WS.CFG["max_epochs"], fixed_epochs=fixed, log=log)
    except Exception as err:  # the sensor is a separate model: its failure must not discard the RUL fit
        warn(f"wear sensor failed (non-fatal): {type(err).__name__}: {err}")
        return dict(error=f"{type(err).__name__}: {err}")
    return dict(best_epoch=r["best_epoch"], monitor_mae_um=r["monitor_mae_um"],
                validation_errors=r["validation_errors"], wall_s=r["wall_s"])


def fit_and_forecast(ds, k, arch, seed, role, fold, s, tails, labels, events, epochs=None, ceilings=None,
                     split=None, report_labels=None):
    """Train on `labels` (fit and monitor tools only) and forecast the prediction tools.

    report_labels (unsealed runs): labels of the prediction tools, attached to the forecasts AFTER
    training for reporting and the adaptation diagnostic; never used by any training step."""
    from wp07_repair.warning import neural_risk300, risk300

    ceilings = ceilings or P["phase_ceilings"]
    start = time.monotonic()
    dev = run_device()
    torch.manual_seed(seed)
    arm, regimes, options = arch_spec(arch)
    if ds not in options.get("datasets", P["datasets"]):
        raise ValueError(f"{arch} is not registered for {ds}")
    drop_p = float(options.get("condition_dropout", 0.0))
    wear_w = float(options.get("wear_auxiliary", 0.0))  # IT-002: weight of the training-only wear target
    inc_w = float(options.get("wear_increment", 0.0))  # IT-004: weight of the within-tool wear increment term
    stage_w = float(options.get("stage_wear", 0.0))  # IT-004: weight of the wear-band stage supervision
    if (inc_w or stage_w or options.get("wear_state")) and not wear_w:
        raise ValueError(f"{arch}: wear_increment, stage_wear and wear_state need wear_auxiliary > 0")
    sp = split or roles_split(ds, k, fold, role)
    fit, monitor = sp["fit"], sp["monitor"]
    tid = task_id(ds, k, arch, seed, role)
    warnings = []

    def warn(msg):
        warnings.append(msg)
        trace(tid, "WARNING " + msg)

    trace(tid, f"start: device {dev}, fit {fit}, monitor {monitor}, predict {sp['predict']}, sealed {sp['sealed']}, "
               + (f"fixed epochs {epochs}" if epochs else f"ceilings {ceilings}") + f", options {options}")
    if set(fit) & set(sp["predict"]) or set(monitor) & set(sp["predict"]):
        raise ValueError("Fit or monitor scope overlaps prediction scope")
    if report_labels:
        own = {str(e) for u in sp["predict"] for e in s[u].ids}
        if not set(report_labels) <= own:
            raise ValueError("report_labels may only hold labels of the prediction tools")
    out_labels = {**labels, **(report_labels or {})}
    fb = fallback_reference([s[u] for u in fit])
    cond = device_conditions([s[u].context for u in fit]).to(dev)
    fusion = make_fusion(arm, options, options.get("carry_forward", P.get("fusion_carry_forward", False))).to(dev)  # A1r: adapters also see each tool's early-life reference
    packer = pack_for(fusion)
    outer_d, fit_d = digest(fold["train"]), digest(fit)

    def get(u, view, rng=None, train=False):
        ev = events[u]
        if train:
            ev = [e for e in ev if e.time < tails[u]["endpoint_s"]]
        return replay(ev, view, rng)[0]

    # Packing (incl. the prefix-reference replay) is a pure function of (traces, fb) and dominated
    # the profile (38% of fit time). Deterministic views are packed once; random training views use
    # a small LRU. Batches are never mutated in place, and the condition embedding (trained in the
    # fusion phase) is recomputed on every call, so results are bit-identical to unmemoized packing.
    from collections import OrderedDict

    packed_keep, packed_lru = {}, OrderedDict()

    def tkey(tr):
        return tuple((p.event, p.time, tuple((a, r.key) for a, r in p.readings.items()), p.interaction) for p in tr)

    def batch(units, traces, keep=False, contexts=None):
        key = (tuple(units), tuple(tkey(tr) for tr in traces))
        if key in packed_keep:
            b0 = packed_keep[key]
        elif key in packed_lru:
            b0 = packed_lru[key]
            packed_lru.move_to_end(key)
        else:
            b0 = to_device(packer(traces, fb), dev)
            if keep:
                packed_keep[key] = b0
            else:
                packed_lru[key] = b0
                if len(packed_lru) > 16:
                    packed_lru.popitem(last=False)
        b = dict(b0)
        c = cond(contexts if contexts is not None else [s[u].context for u in units])
        b["c_event"] = c[:, None].expand(-1, b["times"].shape[1], -1)
        b["c_interval"] = b["c_event"]
        return b

    def targets(traces, b):
        y = torch.full_like(b["times"], torch.nan)
        for i, tr in enumerate(traces):
            y[i, : len(tr)] = torch.tensor([labels.get(p.event, float("nan")) for p in tr], dtype=y.dtype,
                                           device=y.device)
        return y

    def gap(units, traces):
        return torch.tensor([tails[u]["endpoint_s"] - tr[-1].time for u, tr in zip(units, traces)],
                            dtype=torch.double, device=dev)

    def train_batches(epoch):
        us = list(np.random.default_rng([seed, epoch]).permutation(fit))
        for i in range(0, len(us), P["tools_per_update"]):
            units = us[i: i + P["tools_per_update"]]
            trs = [get(u, *train_view(seed, outer_d, fit_d, epoch, u), train=True) for u in units]
            ctx = [UNKNOWN_CONTEXT if condition_hidden(seed, epoch, u, drop_p) else s[u].context for u in units]
            b = batch(units, trs, contexts=ctx)
            yield units, trs, b, targets(trs, b)

    core = None

    monitor_views = {}  # unit -> [(view name, trace key, trace, y, mask)], built once per fit

    def monitor_cases(u):
        if u not in monitor_views:
            cases = []
            for name, v in suites(False):
                tr = get(u, v, train=True)
                b = batch([u], [tr], keep=True)
                y = targets([tr], b)
                cases.append((name, tkey(tr), tr, y, b["query"] & y.isfinite()))
            monitor_views[u] = cases
        return monitor_views[u]

    @torch.no_grad()
    def monitor_score(phase):
        js = []
        for u in monitor:
            memo, metrics = {}, {}
            for name, key, tr, y, m in monitor_cases(u):
                if key not in memo:
                    b = batch([u], [tr], keep=True)
                    if phase == "fusion":
                        mean = distribution(fusion(b, b["c_event"])["direct"])[2]
                        memo[key] = float((mean[m] - y[m]).abs().mean())
                    elif phase == "hmm":
                        o = core.forward_sequence(b)
                        memo[key] = float(objective(o, y, b["query"], gap([u], [tr]), "hmm")[1])
                    else:
                        o = core.forward_sequence(b)
                        memo[key] = float((o["mean"][m] - y[m]).abs().mean())
                metrics[name] = memo[key]
            js.append(criterion(metrics))
        return float(np.mean(js))

    steps_per_epoch = math.ceil(len(fit) / P["tools_per_update"])
    history = {}

    grad = {"named": None, "steps": []}

    def upd(opt, sched, v):
        return update(opt, sched, v, grad["named"], grad["steps"])

    def run_phase(phase, modules, trained, step_fn, names):
        opt, sched = optimizer(modules, ceilings[phase] * steps_per_epoch)
        grad["named"] = [(n, [q for q in m.parameters() if q.requires_grad]) for n, (m, _) in zip(names, modules)]
        limit = ceilings[phase] if epochs is None else epochs[phase]
        best, best_state, since, curve, scores = math.inf, None, 0, [], []
        norms = {n: [] for n in [*names, "total"]}
        clipped = []
        t_phase = time.monotonic()
        trace(tid, f"phase {phase}: up to {limit} epochs x {steps_per_epoch} steps, lr {[g for _, g in modules]}, "
                   + (f"early stopping on {monitor}" if monitor else "fixed epochs (no monitor)"))
        for epoch in range(limit):
            for m in trained:
                m.train()
            grad["steps"] = []
            losses_e = []
            for units, trs, b, y in train_batches(epoch):
                try:
                    losses_e.append(step_fn(opt, sched, units, trs, b, y))
                except RuntimeError as err:  # contract: non-finite losses/gradients fail loudly, reproducibly
                    raise RuntimeError(f"{task_id(ds, k, arch, seed, role)} phase {phase} epoch {epoch} "
                                       f"tools {units} (views from training_view(seed={seed}, epoch={epoch})): {err}") from err
            curve.append(float(np.mean(losses_e)))
            for n in norms:
                norms[n].append(float(np.mean([d.get(n, 0.0) for d in grad["steps"]])))
            clipped.append(float(np.mean([d["total"] > 1 for d in grad["steps"]])))
            for m in trained:
                m.eval()
            if not math.isfinite(curve[-1]):
                raise ArithmeticError(f"{tid}: non-finite training loss in {phase} epoch {epoch}")
            stop = False
            if monitor:
                j = monitor_score(phase)
                if not math.isfinite(j):
                    raise ArithmeticError(f"{tid}: non-finite monitor score in {phase} epoch {epoch}")
                scores.append(j)
                if j < best - 1e-12:
                    best, best_state, since = j, [copy.deepcopy(m.state_dict()) for m in trained], 0
                else:
                    since += 1
                    stop = since >= P["patience"]
            if epoch % 10 == 0 or stop or epoch == limit - 1:
                trace(tid, f"  {phase} epoch {epoch + 1}/{limit}: train {curve[-1]:.4f}"
                           + (f", monitor {scores[-1]:.4f} (best {best:.4f}, {since} since)" if monitor else "")
                           + f", grad {norms['total'][-1]:.3g}, clipped {clipped[-1]:.0%}")
            if stop:
                break
        if monitor:
            for m, st in zip(trained, best_state, strict=True):
                m.load_state_dict(st)
            best_epoch = int(np.argmin(scores)) + 1
        else:
            best_epoch = limit
        history[phase] = dict(best_epoch=best_epoch, epochs_run=len(curve), curve=curve, monitor=scores,
                              grad_norm=norms, clipped_fraction=clipped, wall_s=time.monotonic() - t_phase)
        if not 1 <= best_epoch <= len(curve) <= limit:
            raise AssertionError(f"{tid}: inconsistent {phase} history (best {best_epoch}, run {len(curve)}, "
                                 f"limit {limit})")
        trace(tid, f"phase {phase} done: best epoch {best_epoch}/{len(curve)} run, {time.monotonic() - t_phase:.0f}s"
                   + (f", monitor best {best:.4f} final {scores[-1]:.4f}" if monitor else ""))
        # fault and overfitting indicators (logged and stored in the result; the fit continues)
        if monitor and best_epoch == limit:
            warn(f"{phase}: best epoch is the {limit}-epoch ceiling (still improving: not converged)")
        if monitor and best > 0 and scores[-1] > best * (1 + WARN["overfit_rise"]):
            warn(f"{phase}: monitor rose {scores[-1] / best - 1:.0%} above its best after epoch {best_epoch} "
                 "(overfitting after the restored best state)")
        for n in TRAINED_IN[phase]:
            if norms.get(n) and float(np.median(norms[n])) < WARN["vanishing_grad"]:
                warn(f"{phase}: median gradient norm of {n} is {float(np.median(norms[n])):.2e} (vanishing)")

    with torch.no_grad():
        fusion.fit_scales({u: batch([u], [get(u, View("physical"), train=True)]) for u in fit}, fit)
        if isinstance(fusion, RefFusion):  # tool-balanced early-reference fallback from the FIT tools only
            fusion.set_fallback(embedding_fallback({u: get(u, View("physical"), train=True) for u in fit}))
    positive = [np.mean([np.log(labels[e] / 100) for e in s[u].ids if e in labels]) for u in fit]
    fusion.direct[-1].bias.data[0] = float(np.mean(positive))

    # IT-002 wear-auxiliary target: raw measured flank wear of the FIT tools only (never monitor or prediction
    # tools, never an input). A linear head on the fusion state h predicts wear/100 um in the fusion phase, so
    # the representation the HMM reuses (via the PCA map) is aligned with the physical degradation.
    wear_fit, wear_head, wear_info = {}, None, None
    if wear_w > 0:
        readings = paths.wear_readings(ds)
        for u in fit:
            own = {str(e) for e in s[u].ids}
            wear_fit.update({e: w for e, w in readings.get(u, {}).items() if e in own})
        if not wear_fit:
            raise ValueError(f"{tid}: wear_auxiliary arm but no wear readings for the fit tools")
        with torch.no_grad():
            probe = batch([fit[0]], [get(fit[0], View("physical"), train=True)])
            d_h = fusion(probe, probe["c_event"])["h"].shape[-1]
        wear_head = torch.nn.Linear(d_h, 1).to(dev)
        wear_head.bias.data[0] = float(np.mean(list(wear_fit.values())) / 100)

    def wear_targets(traces, b):
        y = torch.full(b["times"].shape, float("nan"), device=b["times"].device)
        for i, tr in enumerate(traces):
            y[i, : len(tr)] = torch.tensor([wear_fit.get(p.event, float("nan")) for p in tr], device=y.device)
        return y / 100

    def wear_loss(o, traces, b):
        wy = wear_targets(traces, b)
        m = wy.isfinite() & o["active"]
        if not m.any():
            return o["h"].sum() * 0
        pred = wear_head(o["h"]).squeeze(-1)
        loss = torch.nn.functional.huber_loss(pred[m], wy[m])
        if inc_w:  # IT-004: consecutive labelled readings of the same tool: predicted vs measured increment
            dp, dy = [], []
            for i in range(len(traces)):
                idx = m[i].nonzero().flatten()
                if len(idx) > 1:
                    dp.append(torch.diff(pred[i, idx]))
                    dy.append(torch.diff(wy[i, idx]))
            if dp:
                loss = loss + inc_w * torch.nn.functional.huber_loss(torch.cat(dp), torch.cat(dy))
        return loss

    def fusion_step(opt, sched, units, trs, b, y):
        o = fusion(b, b["c_event"])
        v = losses(o, y.float(), b["query"])
        if wear_head is not None:
            v = v + wear_w * wear_loss(o, trs, b)
        return upd(opt, sched, v)

    fusion_modules = [(fusion, P["learning_rates"]["fusion"]), (cond, P["learning_rates"]["condition"])]
    fusion_trained, fusion_names = [fusion, cond], ["fusion", "condition"]
    if wear_head is not None:
        fusion_modules.append((wear_head, P["learning_rates"]["fusion"]))
        fusion_trained.append(wear_head)
        fusion_names.append("wear_head")
    run_phase("fusion", fusion_modules, fusion_trained, fusion_step, fusion_names)
    fusion.eval()
    cond.eval()
    if wear_head is not None:
        wear_head.eval()
        with torch.no_grad():
            errs = []
            for u in fit:
                tr = get(u, View("physical"), train=True)
                b = batch([u], [tr])
                o = fusion(b, b["c_event"])
                wy = wear_targets([tr], b)[0]
                m = wy.isfinite() & o["active"][0]
                if m.any():
                    errs.append(float((wear_head(o["h"][0][m]).squeeze(-1) - wy[m]).abs().mean() * 100))
        wear_info = dict(weight=wear_w, readings=len(wear_fit), fit_tools=len(fit),
                         fit_wear_mae_um=float(np.mean(errs)) if errs else None)
        trace(tid, f"wear auxiliary: {len(wear_fit)} fit readings, fit-tool wear MAE {wear_info['fit_wear_mae_um']} um")
    with torch.no_grad():
        groups = {}
        for u in fit:
            memo, groups[u] = {}, {}
            for name, v in suites():
                tr = get(u, v, train=True)
                key = tuple((p.event, p.time, tuple((a, r.key) for a, r in p.readings.items()), p.interaction)
                            for p in tr)
                if key not in memo:
                    b = batch([u], [tr])
                    o = fusion(b, b["c_event"])
                    memo[key] = o["h"][o["active"]]
                groups[u][name] = memo[key]
        basis = fit_map(groups, fit)
    cond.requires_grad_(False)
    life = float(np.mean([tails[u]["endpoint_s"] for u in fit]))
    extra = 0
    if options.get("wear_state"):
        from .wear_state import DESCRIPTORS, WearState

        extra = DESCRIPTORS
    core = Integrated(life, fb, arm=arm, regimes=regimes, source_components=(fusion, basis), extra=extra).to(dev)
    core.__dict__["condition_module"] = cond  # saved with the weights; not a registered submodule
    if extra:  # IT-004: causal wear-state descriptors (fleet prior rate = mean measured slope of the FIT tools)
        slopes = []
        for u in fit:
            pts = [(p.time, wear_fit[p.event]) for p in get(u, View("physical"), train=True) if p.event in wear_fit]
            if len(pts) >= 3:
                tt, ww = np.array(pts, dtype=float).T
                slopes.append(float(np.polyfit(tt / 1000.0, ww, 1)[0]))
        r0 = float(np.mean(slopes)) if slopes else 20.0
        core.wear_state = WearState(wear_head, d_h, r0).to(dev)
        trace(tid, f"wear state: fleet prior rate {r0:.1f} um/ks from {len(slopes)} fit tools")
    if options.get("life_filter"):  # IT-005: learned recursive life filter, prior = mean life of the FIT tools
        from .life_filter import LifeFilter

        core.life_filter = LifeFilter(core.hmm.config.states, extra, life).to(dev)
        trace(tid, f"life filter: prior life {life:.0f} s, initial gain 0.3")
    stage_edges = None
    if stage_w:  # IT-004: stage s <-> wear band s, band edges = quartiles of the FIT tools' readings below 110 um
        below = [w for w in wear_fit.values() if w < 110.0]
        stage_edges = torch.tensor(np.quantile(below, [0.25, 0.5, 0.75]), dtype=torch.float32, device=dev)
        trace(tid, f"stage wear bands: edges {[round(float(e), 1) for e in stage_edges]} um")

    def stage_loss(o, traces, b):
        wy = wear_targets(traces, b) * 100
        m = wy.isfinite()
        if not m.any():
            return o["D"].sum() * 0
        band = torch.bucketize(wy[m], stage_edges)
        d = o["D"][m].clamp_min(1e-9)
        return -(d.gather(-1, band[:, None].to(torch.long)).squeeze(-1) / d.sum(-1)).log().mean()

    if core.hmm.config.states != 4 * regimes:
        raise AssertionError("Unexpected factorial state count")
    for head in core.heads:
        head.bias.data[0] = float(np.mean(positive))
    lr = P["learning_rates"]
    for phase in ("hmm", "expert", "joint"):
        core.zero_grad(set_to_none=True)
        core.hmm.requires_grad_(phase != "expert")
        core.trunk.requires_grad_(phase != "hmm")
        core.heads.requires_grad_(phase != "hmm")
        if core.wear_state is not None:
            core.wear_state.requires_grad_(True)
            core.wear_state.wear_head.requires_grad_(False)

        def step(opt, sched, units, trs, b, y, phase=phase):
            o = core.forward_sequence(b)
            v = objective(o, y, b["query"], gap(units, trs), phase,
                          consistency=float(options.get("clock_consistency", 0.0)),
                          late=float(options.get("late_overestimation", 0.0)))[0]
            if stage_w and phase != "expert":
                v = v + stage_w * stage_loss(o, trs, b)
            return upd(opt, sched, v)

        mods = [(core.hmm, lr["hmm"]), (core.trunk, lr["trunk"]), (core.heads, lr["heads"])]
        names = ["hmm", "trunk", "heads"]
        if core.wear_state is not None:
            mods.append((core.wear_state, lr["trunk"]))
            names.append("wear_state")
        if core.life_filter is not None:
            core.life_filter.requires_grad_(phase != "hmm")
            mods.append((core.life_filter, lr["trunk"]))
            names.append("life_filter")
        run_phase(phase, mods, [core], step, names)
    core.eval()

    @torch.no_grad()
    def forecast(u, view, full):
        tr = get(u, view)
        b = batch([u], [tr])  # used once: never kept
        o = core.forward_sequence(b)
        i = [j for j, p in enumerate(tr) if p.query]
        q = quantiles(o["filtered"].log_gamma[0, i], o["mu"][0, i], o["sd"][0, i])
        rec = dict(events=[tr[j].event for j in i], tau_s=[float(tr[j].time) for j in i],
                   mean=o["mean"][0, i].tolist(), passage=o["passage_mean"][0, i].tolist(),
                   lo=q[:, 0].tolist(), median=q[:, 1].tolist(), hi=q[:, 2].tolist(),
                   realized=["".join(tr[j].readings) for j in i])
        if full:
            rec.update(ctmc=risk300(o)[0, i].tolist(), neural=neural_risk300(o)[0, i].tolist(),
                       gamma=o["gamma"][0, i].tolist(), mu=o["mu"][0, i].tolist(), sd=o["sd"][0, i].tolist())
        if not sp["sealed"]:
            rec["y"] = [out_labels.get(e, None) for e in rec["events"]]
        check_forecast(rec, f"{tid} tool {u} view {view}")
        return rec

    def adapt(u, zero):
        """Per-tool adaptation diagnostic (configs/wp09.json 'adaptation'); labels of operation <= k only."""
        cfg = P["adaptation"]
        tr = get(u, View("physical"))
        qi = [j for j, p in enumerate(tr) if p.query]
        ops = [tr[j].op for j in qi]
        out = dict(ops=ops, zero=zero["mean"])
        for shot in cfg["shots"]:
            sup = [i for i, j in enumerate(qi) if tr[j].op <= shot and (out_labels.get(tr[j].event) or 0) > 0]
            rec = {}
            if sup:
                ys = np.array([out_labels[tr[qi[i]].event] for i in sup])
                taus = np.array([tr[qi[i]].time for i in sup])
                bias = float(np.mean(np.log(ys / np.maximum(np.asarray(zero["mean"])[sup], 1e-9))))
                rec["bias"] = (np.asarray(zero["mean"]) * math.exp(bias)).tolist()
                end = float(np.mean(taus + ys))
                rec["label_endpoint"] = np.maximum(0.0, end - np.asarray(zero["tau_s"])).tolist()
                tuned = copy.deepcopy(core)
                tuned.hmm.requires_grad_(False)
                params = [p for m in (tuned.trunk, tuned.heads) for p in m.parameters()]
                opt = torch.optim.Adam(params, lr=cfg["finetune_lr"])
                prefix = [p for p in tr if p.op <= shot]  # causal prefix; never reads the tool's endpoint
                bp = batch([u], [prefix])
                yp = torch.tensor([[out_labels.get(p.event, float("nan")) for p in prefix]], dtype=bp["times"].dtype,
                                  device=dev)
                tuned.train()
                for _ in range(cfg["finetune_steps"]):
                    opt.zero_grad(set_to_none=True)
                    loss = objective(tuned.forward_sequence(bp), yp, bp["query"], torch.ones(1, dtype=torch.double, device=dev), "expert")[0]
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1)
                    opt.step()
                tuned.eval()
                with torch.no_grad():
                    rec["finetune"] = tuned.forward_sequence(batch([u], [tr]))["mean"][0, qi].tolist()
                rec["support"] = len(sup)
            out[f"k{shot}"] = rec
        return out

    inner = role.startswith("inner")
    views = list(suites(False)) if inner else list(suites(large=True))  # refit/study: the full 88-view suite
    predictions = {u: {"physical/natural": forecast(u, View("physical"), True),
                       **{n: forecast(u, v, False) for n, v in views if n != "physical/natural"}}
                   for u in sp["predict"]}
    # per-tool adaptation (target-exposed diagnostic): inner validation tools, and the refit's test tools when
    # the run is unsealed; never for study fits
    do_adapt = not sp["sealed"] and (inner or role == "refit")
    adaptation = {u: adapt(u, predictions[u]["physical/natural"]) for u in sp["predict"]} if do_adapt else None
    diagnostics = fit_diagnostics(core, batch, get, fit + monitor, labels, predictions, life, warn, tid)
    sensor = maybe_run_sensor(ds, k, role, dev, options, warn, log=lambda m: trace(tid, m))  # after the forecasts
    trace(tid, f"done in {time.monotonic() - start:.0f}s with {len(warnings)} warning(s)")
    return dict(
        adaptation=adaptation, diagnostics=diagnostics, warnings=warnings, wear_auxiliary=wear_info, wear_sensor=sensor,
        task=task_id(ds, k, arch, seed, role), dataset=ds, fold=k, architecture=arch, seed=seed, role=role,
        fit_scope=fit, monitor_scope=monitor, query_scope=sp["predict"], support_scope=[],
        sealed=sp["sealed"], label_scope=sorted(fold["train"]), history=history, life_s=life,
        fusion_carry_forward=bool(fusion.carry),
        epochs=epochs, ceilings=ceilings, predictions=predictions, wall_s=time.monotonic() - start,
        device=str(dev), embedding_reference=isinstance(fusion, RefFusion),
        weights_sha256=hashlib.sha256(b"".join(v.cpu().numpy().tobytes() for v in core.state_dict().values()
                                               if torch.is_tensor(v))).hexdigest(),
    ), core


def inner_results(ds, k, arch, seed, freeze):
    out = []
    for r in range(4):
        path = result_path(ds, k, arch, seed, f"inner{r}")
        if not path.exists():
            raise FileNotFoundError(f"Refit needs {path}; run the inner tasks first")
        res = json.loads(path.read_bytes())
        if res.get("freeze_sha256") != freeze:
            raise RuntimeError(f"{path} comes from another freeze; it cannot feed this refit")
        if res.get("device", "cpu").split(":")[0] != run_device().type:
            raise RuntimeError(f"{path} was trained on {res.get('device')}; this refit runs on {run_device().type}. "
                               "Never mix devices within a run (resubmit in the same mode).")
        out.append(res)
    return out


def refit_epochs(ds, k, arch, seed, freeze=None):
    best = {}
    for res in inner_results(ds, k, arch, seed, freeze):
        for phase, h in res["history"].items():
            best.setdefault(phase, []).append(h["best_epoch"])
    return {p: int(math.floor(np.median(v) + 0.5)) for p, v in best.items()}


def calibration(ds, k, arch, seed, freeze=None):
    """APPROXIMATE empirical calibration (contract 9.8): fitted on inner models' OOF forecasts and
    applied to the refit model; the same OOF labels also drive architecture selection."""
    from wp07_repair.warning import threshold

    rows = []
    for res in inner_results(ds, k, arch, seed, freeze):
        for u, views in res["predictions"].items():
            p = views["physical/natural"]
            keep = [i for i, y in enumerate(p["y"]) if y is not None and y > 0]
            rows.append({key: np.array(p[key])[keep] for key in ("y", "lo", "median", "hi", "ctmc", "neural")})
    best = None
    for s_ in np.round(np.arange(0.5, 3.0001, 0.05), 2):
        cov = []
        for r in rows:
            c = np.log(r["median"])
            lo, hi = np.exp(c - s_ * (c - np.log(r["lo"]))), np.exp(c + s_ * (np.log(r["hi"]) - c))
            cov.append(np.mean((r["y"] >= lo) & (r["y"] <= hi)))
        if np.mean(cov) >= 0.90:
            best = float(s_)
            break
    eligible = [r for r in rows if (r["y"] <= 300).any() and (r["y"] > 300).any()]
    th = {key: float(threshold([dict(y=r["y"], risk=r[key]) for r in eligible])) if eligible else None
          for key in ("ctmc", "neural")}
    return dict(interval_scale=best if best is not None else 3.0, interval_scale_capped=best is None,
                thresholds=th, oof_tools=len(rows), kind="approximate empirical (inner OOF, applied to refit)")


def bag(ds, k, arch, seed, s, events, core, units, report):
    """Idea 1 (configs/wp09.json 'ensemble'): equal-weight mixture of the 4 inner fits and this refit,
    forecast on the refit's prediction tools under the same views. Same device as the refit."""
    from .ensemble import ensemble, inner_members

    start = time.monotonic()
    dev = run_device()
    members, tasks = inner_members(ds, k, arch, seed, s, dev)
    members.append((core, core.condition_module))
    views = [("physical/natural", View("physical"))] + [(n, v) for n, v in suites(large=True)
                                                        if n != "physical/natural"]
    pred = ensemble(members, events, s, units, views, dev, report if not P.get("seal_test", True) else None)
    tid = task_id(ds, k, arch, seed, "refit")
    for u, vs in pred.items():
        for name, rec in vs.items():
            check_forecast(rec, f"{tid} bag tool {u} view {name}")
    trace(tid, f"bag of {len(members)} fits over {len(views)} views x {len(units)} tools: {time.monotonic() - start:.0f}s")
    return dict(members=tasks + [task_id(ds, k, arch, seed, "refit")], weights="equal", calibrated=False,
                predictions=pred, wall_s=time.monotonic() - start)


LOCK_STALE_S = 6 * 3600  # longer than any element walltime


def slurm_task():
    import os

    job = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    return f"{job}_{os.environ.get('SLURM_ARRAY_TASK_ID', '')}" if job else "-"


def train_view(seed, outer, inner, epoch, tool):
    """Training view of one tool for one epoch. With P["training_outages"] false (IT-001 ablation) every training
    view is natural (no modality dropout); the sampler and its random draws are unchanged, so only the outage
    curriculum is removed. Evaluation views are never affected."""
    view, sampler = training_view(seed, outer, inner, epoch, tool)
    if not P.get("training_outages", True):
        view = View(view.policy, "natural", "FIT")
    return view, sampler


def acquire(dest):
    """Exclusive per-fit lock: two array elements can never run the same fit concurrently."""
    import os
    import socket

    lock = dest.with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{socket.gethostname()} {os.getpid()} {time.time():.0f} {slurm_task()}".encode())
            os.close(fd)
            return lock
        except FileExistsError:
            try:
                holder = lock.read_text().split()
            except OSError:
                holder = []
            mine = slurm_task() != "-" and len(holder) >= 4 and holder[3] == slurm_task()
            if mine or time.time() - lock.stat().st_mtime > LOCK_STALE_S:  # requeued element, or dead holder
                lock.unlink(missing_ok=True)  # holder died long ago
                continue
            return None
    return None


def run_task(ds, k, arch, seed, role, ceilings=None, skip_freeze=False):
    dest = result_path(ds, k, arch, seed, role)
    freeze = None if skip_freeze else check_freeze()
    if dest.exists():
        old = json.loads(dest.read_bytes())
        if old.get("freeze_sha256") == freeze:
            return "skipped"
        raise RuntimeError(f"{dest} exists from another freeze; move it away before rerunning")
    lock = acquire(dest)
    if lock is None:
        raise RuntimeError(f"{dest} is being computed by another process (lock held)")
    if dest.exists() and json.loads(dest.read_bytes()).get("freeze_sha256") == freeze:
        lock.unlink(missing_ok=True)  # finished by another process between the check and the lock
        return "skipped"
    try:
        return _run_locked(ds, k, arch, seed, role, ceilings, freeze, dest)
    finally:
        lock.unlink(missing_ok=True)


def report_labels_for(ds, units, series):
    """Unsealed runs only: labels of `units` for reporting after training (never for training)."""
    if P.get("seal_test", True):
        return None
    raw = Release().read(f"{ds}/{CLOCK[ds]}/targets.json")
    ids = {str(e) for u in units for e in series[u].ids}
    return {r["event_id"]: r["rul_s"] for r in raw["landmarks"] if r["event_id"] in ids and r["rul_valid"]}


def threads():
    return int(os.environ.get("P14_THREADS", P["budget"]["threads_per_fit"]))


def _run_locked(ds, k, arch, seed, role, ceilings, freeze, dest):
    paths.use_all_tool_caches()
    from wp07_repair.inputs import events_for

    torch.set_num_threads(threads())
    fold, s, tails, labels = load_outer(ds, k)
    events = events_for(ds, s)
    epochs = refit_epochs(ds, k, arch, seed, freeze) if role == "refit" else None
    report = report_labels_for(ds, fold["test"], s) if role == "refit" else None
    result, core = fit_and_forecast(ds, k, arch, seed, role, fold, s, tails, labels, events, epochs, ceilings,
                                    report_labels=report)
    if role == "refit":
        result["calibration"] = calibration(ds, k, arch, seed, freeze)
    result["freeze_sha256"] = freeze
    from importlib.metadata import version
    import platform
    result["environment"] = dict(python=platform.python_version(), platform=platform.platform(),
                                 **{m: version(m) for m in ("torch", "numpy", "scipy", "pandas")})
    result["protocol_sha256"] = sha(CONFIG)
    dest.parent.mkdir(parents=True, exist_ok=True)
    import os

    unique = f".{os.getpid()}.tmp"
    pt = dest.with_suffix(".pt")  # every role: later diagnostics need no re-fit
    def cpu(sd):
        return {k2: (v.cpu() if torch.is_tensor(v) else v) for k2, v in sd.items()}

    # everything wp09.reforecast needs to rebuild this fit without re-fitting
    torch.save(dict(weights=cpu(core.state_dict()), conditions=cpu(core.condition_module.state_dict()),
                    observation_map=cpu(core.map), architecture=arch, task=result["task"], freeze=freeze),
               pt.with_suffix(unique))
    pt.with_suffix(unique).replace(pt)
    tmp = dest.with_suffix(unique)
    write_json(tmp, result)
    tmp.replace(dest)  # atomic: a half-written result never looks complete
    if role == "refit" and P.get("ensemble", {}).get("enabled", False):
        # The bag is secondary: it runs only after the primary refit is safely on disk, and a failure is
        # recorded (collect flags it; `python -B -m wp09.ensemble ... --write` recomputes it) instead of
        # discarding the trained refit.
        try:
            result["ensemble"] = bag(ds, k, arch, seed, s, events, core, result["query_scope"], report)
        except Exception as err:  # noqa: BLE001 (any failure of the secondary result)
            msg = f"{type(err).__name__}: {err}"
            trace(result["task"], f"WARNING bag failed, refit kept: {msg}")
            result["ensemble"] = dict(error=msg)
            result["warnings"] = [*result.get("warnings", []), f"bag: failed ({type(err).__name__})"]
        write_json(tmp, result)
        tmp.replace(dest)
    return f"done {result['wall_s']:.0f}s"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("dataset", choices=P["datasets"])
    a.add_argument("fold", type=int, choices=P["outer_folds"])
    a.add_argument("arch", choices=list(P["architectures"]))
    a.add_argument("seed", type=int, choices=P["seeds"])
    a.add_argument("role", choices=ROLES)
    x = a.parse_args()
    print(task_id(x.dataset, x.fold, x.arch, x.seed, x.role), run_task(x.dataset, x.fold, x.arch, x.seed, x.role),
          flush=True)


if __name__ == "__main__":
    main()
