"""Nonastreda passes after the 'dulled' declaration, for wear-threshold endpoints (LABEL_REGISTRATION.md 1).

The WP01 release closes each Nonastreda tool at its first 'dulled' image, but the tools kept cutting
(max flank wear 142-347 um). The release's own native source index lists every pass with its duration
and wave hash. Extended tool = the release rows (unchanged) + the later passes, with
  * clock: the release's non-gap clock imputes time for passes missing from the native index, so it is
    continued, not rebuilt: last release tau + native duration_s of each later pass, only while the
    run/block sequence stays contiguous (stop at a gap). The rule "contiguous step = native duration"
    is asserted on every contiguous pair inside the release first;
  * force: same trailing 8.192 s window and wp02 bank as the release rows, verified against the native
    hash; the release's duplicate rule applies (only the latest member of a shared recording keeps force).
Only the bank is computed for added passes (the other lab descriptors stay NaN; they are not used here).
"""

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from wp01.acquire import sha, verify, wave_hash
from wp02.data import Release
from wp02.features import physical_features

from . import common

CLOCK_TOL = 1e-9


def _key(r):
    return (r["run"], r["block"])


def _next(k):
    run, block = k
    return (run, block + 1) if block < 4 else (run + 1, 1)


def build(data, log=print):
    """{tool: extended ToolData} for the tools in `data` (Nonastreda release ToolData)."""
    from scipy.io import loadmat

    directory = common.CACHE / common._code_hash() / "nonastreda_ext"
    manifest = directory / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text())
        if sorted(m["tools"]) == sorted(data):
            out = {}
            for u in data:
                verify(directory / f"{u}.npz", m["sha256"][u])
                with np.load(directory / f"{u}.npz", allow_pickle=False) as f:
                    out[u] = common.ToolData(tool=u, **{k: f[k] for k in f.files})
            return out
    directory.mkdir(parents=True, exist_ok=True)
    rel = Release()
    native = rel.read("nonastreda/native-source-index.json")
    events = {e["event_id"]: e for e in rel.read("nonastreda/non-gap-v1/inputs.json") if e["kind"] == "pass_end"}
    rows = loadmat(common.raw_root() / "raw/nonastreda/forces_xyz_raw.mat", variable_names=["baseDatastore"],
                   simplify_cells=True)["baseDatastore"]
    mat = {Path(str(r[0])).stem: r[3] for r in rows}
    dropped = {m for g in rel.read("nonastreda/duplicate-decisions.json")["force"] for m in g["members"]
               if m != g["retained"]}
    out, report = {}, {}
    for u, d in data.items():
        passes = sorted((r for r in native if r["tool"] == u), key=_key)
        by_id = {f"{r['rid']}/end": r for r in passes}
        # 1. the release's non-gap clock imputes time for passes missing from the native index, so the
        #    clock is NOT rebuilt from scratch. Rule, checked on the release itself: between two
        #    run/block-contiguous passes the clock advances by exactly the later pass's native duration.
        err = 0.0
        for a, b, ta, tb in zip(d.ids, d.ids[1:], d.tau, d.tau[1:]):
            if _next(_key(by_id[a])) == _key(by_id[b]):
                err = max(err, abs(tb - ta - by_id[b]["duration_s"]))
        if err > CLOCK_TOL:
            raise AssertionError(f"{u}: contiguous-pass clock rule fails on the release ({err} s)")
        # 2. release force hashes equal the native hashes (same acquisition)
        for e in d.ids:
            ev = events[e]
            if ev["source_id"] and by_id[f"{ev['source_id']}/end"]["hash"] != ev["source_hash"]:
                raise AssertionError(f"{u}: native hash differs for {e}")
        # 3. later passes: only the run/block-contiguous continuation of the release (stop at a gap)
        last = _key(by_id[d.ids[-1]])
        extra = []
        for r in passes:
            if _key(r) <= last:
                continue
            if _key(r) != _next(last if not extra else _key(extra[-1])):
                break
            extra.append(r)
        add = {k: [] for k in ("ids", "operation", "tau", "absolute", "joint", "force")}
        op, tau = int(d.operation[-1]), float(d.tau[-1])
        for r in extra:
            op += 1
            tau += r["duration_s"]
            a, j, has = np.full((3, 8), np.nan), np.full(12, np.nan), False
            if r["rid"] not in dropped:  # duplicate rule: only the latest member of a shared recording keeps force
                x = mat[r["rid"]].T
                if wave_hash(x) != r["hash"]:
                    raise AssertionError(f"{u}: wave hash mismatch for {r['rid']}")
                end = r["stop_sample"]
                x = x[max(r["start_sample"], end - 8192):end]
                a, j = physical_features(x, np.arange(len(x)) / 1000.0, 1000.0)
                has = True
            for k, v in zip(add, (f"{r['rid']}/end", op, tau, a, j, has)):
                add[k].append(v)
        n = len(add["ids"])
        nan = lambda *s: np.full((n, *s), np.nan)  # noqa: E731
        ids = np.array([str(e) for e in d.ids] + add["ids"])  # let numpy size the string width (no truncation)
        if not all(e.endswith("/end") for e in ids) or len(set(ids)) != len(ids):
            raise AssertionError(f"{u}: malformed or duplicate event ids")
        ext = replace(d, ids=ids,
                      operation=np.r_[d.operation, np.asarray(add["operation"], dtype=d.operation.dtype)],
                      tau=np.r_[d.tau, np.asarray(add["tau"], float)],
                      absolute=np.concatenate([d.absolute, np.asarray(add["absolute"]).reshape(n, 3, 8)]),
                      joint=np.concatenate([d.joint, np.asarray(add["joint"]).reshape(n, 12)]),
                      catch=np.concatenate([d.catch, nan(3, 24)]), spectral=np.concatenate([d.spectral, nan(3, 3)]),
                      cross=np.concatenate([d.cross, nan(18)]), window=np.concatenate([d.window, nan(3, common.WINDOW)]),
                      force=np.r_[d.force, np.asarray(add["force"], bool)])
        dest = directory / f"{u}.npz"
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **{k: getattr(ext, k) for k in ext.__dataclass_fields__ if k != "tool"})
        os.replace(tmp, dest)
        out[u] = ext
        report[u] = dict(release_passes=len(d.ids), added=n, clock_max_err=float(err))
        log(f"extended {u}: {len(d.ids)} release + {n} later passes (clock err {err:.1e} s)")
    manifest.write_text(json.dumps(dict(tools=sorted(data), report=report,
                                        sha256={u: sha(directory / f"{u}.npz") for u in data}), indent=1))
    return out
