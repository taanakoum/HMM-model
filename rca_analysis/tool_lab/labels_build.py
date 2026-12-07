"""Build and verify the Nonastreda wear-threshold label set (LABEL_REGISTRATION.md 10.2-10.4).

    python -m rca_analysis.tool_lab.labels_build

Output: artifacts/tool_lab/labels/nonastreda-wear-v1/{targets.json, wear.json, selection.json, VERIFY.json,
MANIFEST.json} and LABEL_CARD.md. Labels and the clock only: no model is fitted here.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from wp01.acquire import sha
from wp02.data import Release

from . import common
from . import smoothing as SM

NAME = "nonastreda-wear-v1"
OUT = common.ROOT / "labelsets" / NAME  # tracked: the pipeline reads overlay/ through wp09.paths
PRIMARY = 110.0
GRID = (90.0, 110.0, 130.0)
CLOCK_VERSION = "non-gap-v1+native-continuation"
TOL = 1e-9


def _key(r):
    return (r["run"], r["block"])


def _next(k):
    return (k[0], k[1] + 1) if k[1] < 4 else (k[0] + 1, 1)


def clock(release):
    """{tool: [(event_id, tau, source)]}: release pass ends, then the contiguous native continuation."""
    native = release.read("nonastreda/native-source-index.json")
    events = [e for e in release.read("nonastreda/non-gap-v1/inputs.json") if e["kind"] == "pass_end"]
    out, checks = {}, {}
    for u in sorted({e["tool"] for e in events}, key=lambda s: int(s[1:])):
        ev = [e for e in events if e["tool"] == u]
        nat = sorted((r for r in native if r["tool"] == u), key=_key)
        by = {f"{r['rid']}/end": r for r in nat}
        rows = [(e["event_id"], float(e["tau_s"]), "release") for e in ev]
        # rule check inside the release: contiguous steps equal native durations
        worst = 0.0
        for (a, ta, _), (b, tb, _) in zip(rows, rows[1:]):
            if a in by and b in by and _next(_key(by[a])) == _key(by[b]):
                worst = max(worst, abs(tb - ta - by[b]["duration_s"]))
        last, tau = _key(by[rows[-1][0]]), rows[-1][1]
        added = 0
        for r in nat:
            if _key(r) <= last:
                continue
            if _key(r) != _next(last):
                break
            tau += r["duration_s"]
            rows.append((f"{r['rid']}/end", tau, "native-continuation"))
            last = _key(r)
            added += 1
        out[u] = rows
        checks[u] = dict(release_events=len(ev), added=added, contiguous_step_max_err=worst)
    return out, checks


def wear_readings():
    with open(common.raw_root() / "raw/nonastreda/labels_reg.csv", newline="") as f:
        return {r["id"] + "/end": float(r["flank_wear"]) for r in csv.DictReader(f) if r["flank_wear"] not in ("", "nan")}


def tool_series(rows, wear):
    t = np.array([tau for e, tau, _ in rows if e in wear])
    y = np.array([wear[e] for e, tau, _ in rows if e in wear])
    return t, y


def select_method(clk, wear, train_tools):
    """10.2: label reliability = median per-tool subsampling SD of T_110; tie within 10 % keeps iso."""
    table = {}
    for m in SM.METHODS:
        sds = [SM.subsample_sd(*tool_series(clk[u], wear), PRIMARY, m)[0] for u in train_tools]
        table[m] = dict(median_sd_s=float(np.nanmedian(sds)), per_tool_sd_s=dict(zip(train_tools, map(float, sds))))
    best = min(table, key=lambda m: table[m]["median_sd_s"])
    chosen = "iso" if table[best]["median_sd_s"] >= 0.9 * table["iso"]["median_sd_s"] else best
    diffs = {}
    for m in SM.METHODS:
        e = [(SM.endpoint(*tool_series(clk[u], wear), PRIMARY, m), SM.endpoint(*tool_series(clk[u], wear), PRIMARY, "iso"))
             for u in train_tools]
        diffs[m] = float(np.mean([abs(a - b) for a, b in e if a is not None and b is not None]))
    return chosen, dict(criterion="median subsampling SD of T_110 over outer-fold-0 training tools; tie within 10 % keeps iso",
                        table=table, mean_abs_endpoint_diff_vs_iso_s=diffs, chosen=chosen)


def build(release=None):
    release = release or Release()
    clk, clock_checks = clock(release)
    wear = wear_readings()
    folds = release.read("nonastreda/folds.json")[0]
    method, selection = select_method(clk, wear, folds["train"])
    landmarks, tails, traj = [], [], {}
    for u, rows in clk.items():
        t, y = tool_series(rows, wear)
        o = np.argsort(t, kind="stable")
        smooth = SM.METHODS[method](t[o], y[o])
        traj[u] = [dict(event_id=e, tau_s=tau, source=s, wear_um=wear.get(e),
                        wear_smoothed_um=(float(smooth[list(t[o]).index(tau)]) if e in wear else None)) for e, tau, s in rows]
        ends = {}
        for W in GRID:
            # registered rule (10.4.6): exact only with physical evidence, i.e. some raw reading reaches W;
            # otherwise censored at the last observed time even if a smooth curve would extrapolate past W
            T = SM.crossing(t[o], smooth, W) if y.max() >= W else None
            T_iso = SM.endpoint(t, y, W, "iso") if y.max() >= W else None
            sd, n_ok = SM.subsample_sd(t, y, W, method)
            ends[W] = (T, sd, n_ok, T_iso)
        for W in GRID:
            T, sd, n_ok, T_iso = ends[W]
            tails.append(dict(dataset="nonastreda", tool=u, threshold_um=W, primary=W == PRIMARY,
                              target_kind="time_to_wear_threshold", endpoint_rule=f"first_passage_{method}_flank_wear_v1",
                              clock_version=CLOCK_VERSION, endpoint_kind="exact" if T is not None else "censored",
                              endpoint_s=T if T is not None else float(t.max()), endpoint_sd_s=sd,
                              endpoint_iso_s=T_iso, subsample_crossings=n_ok, last_observed_s=float(t.max()),
                              max_reading_um=float(y.max()), readings=int(len(t))))
            for e, tau, s in rows:
                valid = T is not None and tau < T
                landmarks.append(dict(event_id=e, tool=u, threshold_um=W, target_kind="time_to_wear_threshold",
                                      endpoint_rule=f"first_passage_{method}_flank_wear_v1", clock_version=CLOCK_VERSION,
                                      source=s, tau_s=tau, rul_s=(T - tau) if valid else None, rul_valid=bool(valid),
                                      rul_lower_bound_s=(float(t.max()) - tau) if T is None and tau < t.max() else None))
    targets = dict(name=NAME, primary_threshold_um=PRIMARY, thresholds_um=list(GRID), method=method,
                   landmarks=landmarks, tails=tails)
    provenance = dict(release=release.root.name, labels_reg_sha256=sha(common.raw_root() / "raw/nonastreda/labels_reg.csv"),
                      code_sha256={p: sha(Path(__file__).with_name(p)) for p in ("labels_build.py", "smoothing.py")})
    return targets, dict(trajectories=traj), selection, clock_checks, provenance


def _dump(obj):
    return json.dumps(obj, indent=1, sort_keys=True, default=float).encode()


def write(dest, targets, wear, selection, provenance):
    dest.mkdir(parents=True, exist_ok=True)
    files = {"targets.json": targets, "wear.json": wear, "selection.json": selection, "provenance.json": provenance}
    for n, o in files.items():
        (dest / n).write_bytes(_dump(o))
    return {n: hashlib.sha256((dest / n).read_bytes()).hexdigest() for n in files}


# ----------------------------------------------------------------------------- verification (10.4)
def verify(targets, clock_checks, release):
    V = {}
    rel_ev = {e["event_id"]: e["tau_s"] for e in release.read("nonastreda/non-gap-v1/inputs.json") if e["kind"] == "pass_end"}
    lm = targets["landmarks"]
    prim = [x for x in lm if x["threshold_um"] == PRIMARY]
    # 1 clock
    V["clock_release_exact"] = all(abs(x["tau_s"] - rel_ev[x["event_id"]]) <= TOL for x in prim if x["source"] == "release")
    V["clock_rule_max_err_s"] = max(c["contiguous_step_max_err"] for c in clock_checks.values())
    V["clock_rule_ok"] = V["clock_rule_max_err_s"] <= TOL
    V["release_events_all_present"] = set(rel_ev) <= {x["event_id"] for x in prim}
    # 3 invariants
    ok_inv = True
    for W in GRID:
        for u in {x["tool"] for x in lm}:
            rows = [x for x in lm if x["threshold_um"] == W and x["tool"] == u]
            tail = next(t for t in targets["tails"] if t["tool"] == u and t["threshold_um"] == W)
            valid = [x for x in rows if x["rul_valid"]]
            taus = [x["tau_s"] for x in rows]
            ok_inv &= all(b > a for a, b in zip(taus, taus[1:]))
            if tail["endpoint_kind"] == "exact":
                ok_inv &= all(x["rul_s"] > 0 and abs(x["rul_s"] - (tail["endpoint_s"] - x["tau_s"])) <= 1e-6 for x in valid)
                ok_inv &= all(not x["rul_valid"] for x in rows if x["tau_s"] >= tail["endpoint_s"])
                ok_inv &= tail["endpoint_s"] <= tail["last_observed_s"] + TOL
            else:
                ok_inv &= not valid
    V["invariants_ok"] = bool(ok_inv)
    ids = [x["event_id"] for x in prim]
    V["event_ids_unique"] = len(ids) == len(set(ids))
    V["event_id_format"] = all(e.endswith("/end") and e.split("/")[0][0] == "T" for e in ids)
    V["no_nan"] = all(np.isfinite(x["rul_s"]) for x in lm if x["rul_valid"])
    return V


def independent_endpoints(clk, wear, W):
    """5: re-derivation with the hand-written PAV (no sklearn), separate code path."""
    out = {}
    for u, rows in clk.items():
        pts = sorted((tau, wear[e]) for e, tau, _ in rows if e in wear)
        t = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        out[u] = SM.crossing(t, SM.pav(y), W) if len(t) else None
    return out


def independent_power(t, y, W):
    """Separate implementation of the power fit: closed-form simple regression per c (no lstsq), b >= 0."""
    best = None
    for c in SM.C_GRID:
        x = (t / SM.TREF) ** c
        xm, ym = x.mean(), y.mean()
        b = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
        a = ym - b * xm
        if b < 0:
            a, b = ym, 0.0
        fit = a + b * x
        sse = ((y - fit) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, fit)
    return SM.crossing(t, best[1], W)


def local_bias(t, y, W, method, k=4):
    """Mean reading residual (reading - smoothed) over the k readings on each side of the crossing (um)."""
    o = np.argsort(t, kind="stable")
    t, y = t[o], y[o]
    fit = SM.METHODS[method](t, y)
    T = SM.crossing(t, fit, W)
    if T is None:
        return None
    i = int(np.searchsorted(t, T))
    sl = slice(max(0, i - k), min(len(t), i + k))
    return float(np.mean(y[sl] - fit[sl]))


def inputs_overlay(release, verify_raw=True):
    """Release inputs extended past the old 'dulled' closure (IT-001, owner's permission 2026-12-07).

    Per tool: every release event is kept byte-identical. The release ends with the declared-dulled pass end
    and withholds the photo after it; that photo is added, then each run/block-contiguous later native pass
    becomes a pass_end (force = native recording unless the release's duplicate rule drops it) followed by
    its inspection (the tool photo), on the release's clock continued with native durations."""
    from scipy.io import loadmat

    from wp01.acquire import wave_hash

    events = release.read("nonastreda/non-gap-v1/inputs.json")
    native = sorted(release.read("nonastreda/native-source-index.json"), key=lambda r: (r["tool"], _key(r)))
    dropped = {m for g in release.read("nonastreda/duplicate-decisions.json")["force"] for m in g["members"]
               if m != g["retained"]}
    mat = None
    if verify_raw:
        rows = loadmat(common.raw_root() / "raw/nonastreda/forces_xyz_raw.mat", variable_names=["baseDatastore"],
                       simplify_cells=True)["baseDatastore"]
        mat = {Path(str(r[0])).stem: r[3] for r in rows}
    out, added = [], {}
    tools = list(dict.fromkeys(e["tool"] for e in events))  # the release's own tool order
    for u in tools:
        ev = [e for e in events if e["tool"] == u]
        closure = ev[-1]  # the declared pass: its force is kept (duplicate rule aside), its photo withheld
        rid_c = closure["event_id"].split("/")[0]
        if closure["kind"] != "pass_end" or (closure["source_id"] is None) != (rid_c in dropped):
            raise AssertionError(f"{u}: release does not end with the declared pass (force per duplicate rule)")
        by = {r["rid"]: r for r in native if r["tool"] == u}
        rid0 = closure["event_id"].split("/")[0]
        keep = ev[:-1]
        out.extend(keep)
        k, op, tau = _key(by[rid0]), int(closure["operation"]), float(closure["tau_s"])
        seq = [by[rid0]]
        for r in (r for r in native if r["tool"] == u and _key(r) > k):
            if _key(r) != _next(_key(seq[-1])):
                break
            seq.append(r)
        for i, r in enumerate(seq):
            if i:
                op += 1
                tau += r["duration_s"]
            force = r["rid"] not in dropped
            if force and verify_raw and wave_hash(mat[r["rid"]].T) != r["hash"]:
                raise AssertionError(f"{u}: force hash mismatch {r['rid']}")
            if verify_raw and sha(common.raw_root() / "raw/nonastreda" / r["image"]) != r["image_hash"]:
                raise AssertionError(f"{u}: photo hash mismatch {r['image']}")
            out.append(dict(dataset="nonastreda", tool=u, event_id=f"{r['rid']}/end", kind="pass_end", operation=op,
                            tau_s=tau if i else float(closure["tau_s"]), dt_s=float(closure["dt_s"]) if i == 0 else r["duration_s"],
                            source_id=r["rid"] if force else None, source_hash=r["hash"] if force else None,
                            capture_ns=None, availability_ns=None, availability_basis="completed_pass",
                            clock_version="non-gap-v1"))
            out.append(dict(dataset="nonastreda", tool=u, event_id=f"{r['rid']}/image", kind="inspection", operation=op,
                            tau_s=tau if i else float(closure["tau_s"]), dt_s=0.0, source_id=r["image"],
                            source_hash=r["image_hash"], capture_ns=None, availability_ns=None,
                            availability_basis="ordinal_after_pass", clock_version="non-gap-v1"))
        added[u] = dict(release_events=len(ev), passes_completed_or_added=len(seq))
    return out, added


def overlay(release, targets, variant="primary", inputs=None):
    """Release-format targets for nonastreda/non-gap-v1, one landmark row per input event (release order), labels
    from the wear endpoint. Pass ends before the endpoint are valid; inspection rows stay invalid (as in the
    release); rows at/after the endpoint are invalid with rul_s 0. `inputs`: the (extended) event list."""
    if inputs is None:
        inputs = release.read("nonastreda/non-gap-v1/inputs.json")
    rel_t = dict(landmarks=[dict(event_id=e["event_id"]) for e in inputs],
                 tails=release.read("nonastreda/non-gap-v1/targets.json")["tails"])
    ev = {e["event_id"]: e for e in inputs}
    tails = {t["tool"]: t for t in targets["tails"] if t["primary"]}
    key = "endpoint_s" if variant == "primary" else "endpoint_iso_s"
    rule = (f"first_passage_{targets['method']}_flank_wear_{PRIMARY:.0f}um_v1" if variant == "primary"
            else f"first_passage_iso_flank_wear_{PRIMARY:.0f}um_v1")
    lm = []
    for r in rel_t["landmarks"]:
        e = ev[r["event_id"]]
        T = tails[e["tool"]][key]
        tau = float(e["tau_s"])
        valid = e["kind"] == "pass_end" and tau < T
        lm.append(dict(event_id=r["event_id"], target_kind="time_to_wear_threshold", endpoint_rule=rule,
                       clock_version="non-gap-v1", rul_s=max(T - tau, 0.0), rul_valid=bool(valid)))
    out_tails = []
    for rt in rel_t["tails"]:
        u = rt["tool"]
        T = tails[u][key]
        prior = [e for e in ev.values() if e["tool"] == u and e["tau_s"] < T]
        last = max(prior, key=lambda e: (e["tau_s"], e["kind"] == "inspection"))
        out_tails.append(dict(dataset="nonastreda", tool=u, target_kind="time_to_wear_threshold", endpoint_rule=rule,
                              clock_version="non-gap-v1", endpoint_kind="exact",
                              final_prefix_event_id=last["event_id"], endpoint_event_id=f"{u}/flank_wear_{PRIMARY:.0f}um",
                              declaration_after_event_id=None, declaration_basis="first_passage_of_measured_flank_wear",
                              endpoint_s=T, endpoint_gap_s=T - float(last["tau_s"]), censor_gap_s=None, closure_output_s=0,
                              threshold_um=PRIMARY, endpoint_sd_s=tails[u]["endpoint_sd_s"], label_set=NAME, variant=variant))
    return dict(landmarks=lm, tails=out_tails)


def verify_inputs_overlay(inputs, release):
    rel = release.read("nonastreda/non-gap-v1/inputs.json")
    ids = [e["event_id"] for e in inputs]
    out_by = {e["event_id"]: e for e in inputs}
    same = all(out_by.get(e["event_id"]) == e for e in rel)  # every release event, the closure included
    order = True
    for u in {e["tool"] for e in inputs}:
        evs = [e for e in inputs if e["tool"] == u]
        order &= all(b["tau_s"] >= a["tau_s"] and b["operation"] >= a["operation"] for a, b in zip(evs, evs[1:]))
        order &= all(evs[i]["kind"] == "pass_end" and evs[i + 1]["kind"] == "inspection"
                     and evs[i + 1]["event_id"].split("/")[0] == evs[i]["event_id"].split("/")[0]
                     for i in range(len([e for e in rel if e["tool"] == u]) - 1, len(evs) - 1, 2))
    return dict(inputs_release_events_unchanged=same, inputs_ids_unique=len(ids) == len(set(ids)),
                inputs_release_ids_kept=set(e["event_id"] for e in rel) <= set(ids), inputs_order_ok=bool(order),
                inputs_events=len(inputs), release_events=len(rel))


def verify_overlay(ov, release, inputs=None):
    if inputs is None:
        inputs = release.read("nonastreda/non-gap-v1/inputs.json")
    rel_t = dict(landmarks=[dict(event_id=e["event_id"]) for e in inputs],
                 tails=release.read("nonastreda/non-gap-v1/targets.json")["tails"])
    ev = {e["event_id"]: e for e in inputs}
    T = {t["tool"]: t["endpoint_s"] for t in ov["tails"]}
    rows_ok = [a["event_id"] for a in rel_t["landmarks"]] == [b["event_id"] for b in ov["landmarks"]]
    logic = all((x["rul_valid"] == (ev[x["event_id"]]["kind"] == "pass_end" and ev[x["event_id"]]["tau_s"] < T[ev[x["event_id"]]["tool"]]))
                and abs(x["rul_s"] - max(T[ev[x["event_id"]]["tool"]] - ev[x["event_id"]]["tau_s"], 0)) < 1e-9
                and (not x["rul_valid"] or x["rul_s"] > 0) for x in ov["landmarks"])
    tools_ok = sorted(T) == sorted(t["tool"] for t in rel_t["tails"]) and all(t["endpoint_kind"] == "exact" for t in ov["tails"])
    gaps_ok = all(t["endpoint_gap_s"] >= 0 for t in ov["tails"])
    return dict(overlay_rows_match_release=rows_ok, overlay_label_logic_ok=bool(logic), overlay_tools_ok=tools_ok,
                overlay_gaps_ok=gaps_ok, overlay_valid_rows=sum(x["rul_valid"] for x in ov["landmarks"]),
                release_valid_rows=sum(x["rul_valid"] for x in release.read("nonastreda/non-gap-v1/targets.json")["landmarks"]))


def main():
    release = Release()
    targets, wear, selection, clock_checks, provenance = build(release)
    h1 = write(OUT, targets, wear, selection, provenance)
    targets2, wear2, selection2, _, provenance2 = build(release)  # 4 determinism
    tmp = OUT.parent / (NAME + "-rebuild")
    h2 = write(tmp, targets2, wear2, selection2, provenance2)
    V = verify(targets, clock_checks, release)
    V["deterministic"] = h1 == h2
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    clk, _ = clock(release)
    w = wear_readings()
    prim = {t["tool"]: t for t in targets["tails"] if t["primary"]}
    method = targets["method"]
    # 5 independent re-derivations: hand-written PAV for the isotonic path (plumbing of the iso option),
    #   closed-form regression for the power path (the chosen method)
    ind = independent_endpoints(clk, w, PRIMARY)
    iso_b = {u: SM.endpoint(*tool_series(clk[u], w), PRIMARY, "iso") for u in clk}
    V["independent_pav_vs_sklearn_iso_max_diff_s"] = max(abs(ind[u] - iso_b[u]) for u in clk if ind[u] is not None)
    V["independent_pav_ok"] = V["independent_pav_vs_sklearn_iso_max_diff_s"] <= 1e-6
    if method == "power":
        ip = {u: independent_power(*tool_series(clk[u], w), PRIMARY) for u in clk}
        V["independent_power_max_diff_s"] = max(abs(ip[u] - prim[u]["endpoint_s"]) for u in prim if ip[u] is not None)
        V["independent_power_ok"] = V["independent_power_max_diff_s"] <= 1e-6
    # 2 reproduction of the lab study's (isotonic) endpoints by the builder's isotonic path, 8 training tools
    from . import extended, wear as WR
    rel = common.load("nonastreda")
    data = extended.build(rel, log=lambda s: None)
    lab = WR.endpoints(data, WR.observations("nonastreda", data), PRIMARY)
    V["lab_reproduction_iso_max_diff_s"] = max(abs(lab[u].time - iso_b[u]) for u in lab)
    V["lab_reproduction_ok"] = V["lab_reproduction_iso_max_diff_s"] <= 1e-6
    # accuracy of the chosen smoothing at the threshold (stability is not accuracy)
    V["local_bias_um"] = {u: dict(chosen=local_bias(*tool_series(clk[u], w), PRIMARY, method),
                                  iso=local_bias(*tool_series(clk[u], w), PRIMARY, "iso")) for u in clk}
    V["mean_abs_local_bias_um"] = dict(
        chosen=float(np.mean([abs(v["chosen"]) for v in V["local_bias_um"].values() if v["chosen"] is not None])),
        iso=float(np.mean([abs(v["iso"]) for v in V["local_bias_um"].values() if v["iso"] is not None])))
    V["endpoint_shift_chosen_vs_iso_s"] = {u: prim[u]["endpoint_s"] - iso_b[u] for u in prim if iso_b[u] is not None}
    # dependence on how long the tool ran past W: refit using only readings up to the first raw reading >= W + 30 um
    trunc = {}
    for u in clk:
        t, y = tool_series(clk[u], w)
        o = np.argsort(t, kind="stable")
        t, y = t[o], y[o]
        hit = np.flatnonzero(y >= PRIMARY + 30)
        if len(hit) and hit[0] + 1 < len(t):
            e = SM.endpoint(t[:hit[0] + 1], y[:hit[0] + 1], PRIMARY, method)
            trunc[u] = None if e is None else e - prim[u]["endpoint_s"]
    V["run_past_W_dependence_s"] = trunc
    V["run_past_W_mean_abs_s"] = float(np.mean([abs(v) for v in trunc.values() if v is not None]))
    # 7 comparison with the current labels
    cur = {t["tool"]: t["endpoint_s"] for t in release.read("nonastreda/non-gap-v1/targets.json")["tails"]}
    V["comparison_current_vs_wear110"] = {u: dict(current_dulled_s=cur[u], wear110_s=prim[u]["endpoint_s"],
                                                  shift_s=prim[u]["endpoint_s"] - cur[u],
                                                  endpoint_sd_s=prim[u]["endpoint_sd_s"]) for u in prim}
    # release-format overlay consumed by wp09.paths (primary + isotonic alternative)
    (OUT / "overlay").mkdir(exist_ok=True)
    ext, added = inputs_overlay(release)  # IT-001: inputs past the old closure, raw hashes verified
    V.update(verify_inputs_overlay(ext, release))
    V["inputs_added_per_tool"] = added
    (OUT / "overlay" / "inputs.non-gap-v1.json").write_bytes(_dump(dict(content=ext)))
    for variant, fname in (("primary", "targets.non-gap-v1.json"), ("iso", "targets.non-gap-v1.iso.json")):
        ov = overlay(release, targets, variant, inputs=ext)
        V.update({f"{k}[{variant}]": v for k, v in verify_overlay(ov, release, inputs=ext).items()})
        (OUT / "overlay" / fname).write_bytes(_dump(dict(content=ov)))
    V["all_pass"] = all(v for k, v in V.items()
                        if k.split("[")[0].endswith(("_ok", "_exact", "deterministic", "present", "unique", "format", "no_nan",
                                                     "match_release", "unchanged", "kept")))
    (OUT / "VERIFY.json").write_bytes(_dump(V))
    manifest = {str(p.relative_to(OUT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"}
    (OUT / "MANIFEST.json").write_bytes(_dump(manifest))
    print(json.dumps({k: v for k, v in V.items() if k not in ("comparison_current_vs_wear110", "local_bias_um")},
                     indent=1, default=float))
    print("local bias per tool (um):", {u: (round(v["chosen"], 1), round(v["iso"], 1)) for u, v in V["local_bias_um"].items()})
    print("method:", method, json.dumps(selection["table"], default=float)[:600])
    for u, c in V["comparison_current_vs_wear110"].items():
        print(f"{u:4s} current {c['current_dulled_s']:7.0f}  wear110 {c['wear110_s']:7.0f}  shift {c['shift_s']:+6.0f}  sd {c['endpoint_sd_s']:5.0f}")


if __name__ == "__main__":
    main()
