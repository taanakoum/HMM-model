#!/usr/bin/env python3
"""Integrity guard: refuse any change that makes tests or the evaluation easier (stdlib only, uses git + ast).

Compares two commits (default: the open iteration's starting commit vs HEAD, plus the working tree) and reports
VIOLATIONS. Any violation makes compare.py return INVALID and ledger.py refuse `accepted`; there is no agent-side
override (a human must approve in DECISIONS.md and re-run with --human-approved <DECISIONS anchor>).

Checked
  tests/**:  a test function removed or renamed; fewer assertions in a test; a new skip / skipIf / skipTest /
             expectedFailure; a loosened tolerance (places down; delta/atol/rtol/tol/msg-free numeric bound up);
             a test file deleted; assertions turned into prints/comments (assert count drop catches it)
  evaluation definition: configs/wp09.json keys that define what is scored (outer_folds, datasets, near_end_s,
             warning_horizon_s, metrics, controls_at_scoring, test_predictions, selection, calibration,
             seal_test, target_exposed_at_scoring, run_datasets beyond scope); configs/outages.yaml;
             wp05.pilot.suites / SUBSETS / criterion source; wp09/score.py; wp09/recompute.py; artifacts/wp01/**
  data scope: tools dropped from folds (release is protected anyway)

  python3 tools/rca/guard_tests.py [--base COMMIT] [--head COMMIT|WORKTREE] [--json]
"""

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rca_common as C  # noqa: E402

EVAL_KEYS = ("outer_folds", "datasets", "near_end_s", "warning_horizon_s", "metrics", "controls_at_scoring",
             "test_predictions", "selection", "calibration", "seal_test", "target_exposed_at_scoring",
             "control_ridge", "studies")
EVAL_FILES = ("configs/outages.yaml", "wp09/score.py", "wp09/recompute.py")
EVAL_FUNCS = {"wp05/pilot.py": ("suites", "criterion"), "wp05/replay.py": ("SUBSETS",)}
TOL_KW = {"delta", "atol", "rtol", "tol", "rel_tol", "abs_tol"}


def show(commit, path):
    if commit == "WORKTREE":
        p = C.root() / path
        return p.read_text(encoding="utf8") if p.exists() else None
    r = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=C.root(), capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def files(commit, prefix):
    if commit == "WORKTREE":
        return sorted(str(p.relative_to(C.root())).replace("\\", "/") for p in (C.root() / prefix).rglob("*.py"))
    out = C.git("ls-tree", "-r", "--name-only", commit, "--", prefix)
    return [f for f in out.splitlines() if f.endswith(".py")]


def is_assert(call):
    f = call.func
    name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
    return name.startswith("assert") or name in ("fail",)


def test_stats(src):
    """{qualified test name: dict(asserts, skips, tolerances[list of (kw, value)])}"""
    out = {}
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return {"__syntax_error__": dict(asserts=0, skips=0, tol=[], err=str(e))}

    def visit(node, prefix=""):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                skip_cls = sum(1 for d in ch.decorator_list if "skip" in ast.unparse(d) or "expectedFailure" in ast.unparse(d))
                visit(ch, prefix + ch.name + ".")
                if skip_cls:
                    out[prefix + ch.name + ".__class_skip__"] = dict(asserts=0, skips=skip_cls, tol=[])
            elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)) and ch.name.startswith("test"):
                asserts, skips, tol = 0, 0, []
                for d in ch.decorator_list:
                    t = ast.unparse(d)
                    if "skip" in t or "expectedFailure" in t:
                        skips += 1
                for n in ast.walk(ch):
                    if isinstance(n, ast.Assert):
                        asserts += 1
                    elif isinstance(n, ast.Call):
                        if is_assert(n):
                            asserts += 1
                            for kw in n.keywords:
                                if kw.arg in TOL_KW | {"places"} and isinstance(kw.value, ast.Constant) \
                                        and isinstance(kw.value.value, (int, float)):
                                    tol.append((kw.arg, float(kw.value.value)))
                        t = ast.unparse(n.func)
                        if t.endswith("skipTest") or t.endswith("skip"):
                            skips += 1
                        if t.endswith(("isclose", "allclose", "assert_allclose")):
                            for kw in n.keywords:
                                if kw.arg in TOL_KW and isinstance(kw.value, ast.Constant) \
                                        and isinstance(kw.value.value, (int, float)):
                                    tol.append((kw.arg, float(kw.value.value)))
                out[prefix + ch.name] = dict(asserts=asserts, skips=skips, tol=tol)
    visit(tree)
    return out


def func_sources(src, names):
    out = {}
    if src is None:
        return out
    tree = ast.parse(src)
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names:
            out[n.name] = ast.dump(n)
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id in names:
                    out[t.id] = ast.dump(n.value)
    return out


def check(base, head):
    v = []
    bt, ht = files(base, "tests"), files(head, "tests")
    for f in sorted(set(bt) - set(ht)):
        v.append(f"test file deleted: {f}")
    for f in sorted(set(bt) & set(ht)):
        a, b = test_stats(show(base, f) or ""), test_stats(show(head, f) or "")
        for name, sa in a.items():
            sb = b.get(name)
            if sb is None:
                v.append(f"{f}::{name} removed or renamed")
                continue
            if sb["asserts"] < sa["asserts"]:
                v.append(f"{f}::{name} assertions {sa['asserts']} -> {sb['asserts']}")
            if sb["skips"] > sa["skips"]:
                v.append(f"{f}::{name} new skip/expectedFailure")
            ta, tb = dict(sa["tol"]), dict(sb["tol"])
            for k in set(ta) & set(tb):
                if (k == "places" and tb[k] < ta[k]) or (k != "places" and tb[k] > ta[k]):
                    v.append(f"{f}::{name} tolerance {k} loosened {ta[k]} -> {tb[k]}")
        for name, sb in b.items():
            if name.endswith("__class_skip__") and name not in a:
                v.append(f"{f}::{name} class-level skip added")
    pa, pb = show(base, "configs/wp09.json"), show(head, "configs/wp09.json")
    if pa and pb:
        ja, jb = json.loads(pa), json.loads(pb)
        for k in EVAL_KEYS:
            if ja.get(k) != jb.get(k):
                v.append(f"configs/wp09.json evaluation key '{k}' changed")
    for f in EVAL_FILES:
        if show(base, f) != show(head, f):
            v.append(f"evaluation-defining file changed: {f}")
    for f, names in EVAL_FUNCS.items():
        if func_sources(show(base, f), names) != func_sources(show(head, f), names):
            v.append(f"evaluation-defining code changed: {f}::{'/'.join(names)}")
    if head != "WORKTREE":
        rel = C.git("diff", "--name-only", base, head, "--", "artifacts/wp01")
        if rel and C.git("diff", "--name-only", "62330da", head, "--", "artifacts/wp01"):  # 62330da: owner-authorised byte-exact release restore (Q-001)
            v.append(f"locked release changed: {rel.splitlines()[:5]}")
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    base = a.base
    if not base:
        it = C.current_iteration()
        if not it:
            raise SystemExit("no open iteration: pass --base")
        base = it["commit_open"]
    viol = check(base, a.head)
    if a.head == "HEAD":
        viol += [x + " (uncommitted)" for x in check("HEAD", "WORKTREE") if x not in viol]
    if a.json:
        print(json.dumps(dict(base=base, head=a.head, violations=viol), indent=1))
    else:
        print("INTEGRITY OK" if not viol else "INTEGRITY VIOLATIONS:\n  " + "\n  ".join(viol))
    sys.exit(1 if viol else 0)


if __name__ == "__main__":
    main()
