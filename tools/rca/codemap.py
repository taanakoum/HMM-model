#!/usr/bin/env python3
"""Code map of the repository for RCA: which folder holds which modules, what each module and function does,
who imports whom, which configs/artifacts/env vars each part reads, which tests cover which modules
(stdlib only: ast + regex; deterministic, so `--check` can tell when the map is stale).

Writes
  CODEMAP.md          human map (generated; per-module notes merged in from notes/codemap_notes.md)
  .rca/codemap.json   machine map + structure hash

  python3 tools/rca/codemap.py --write        # regenerate after any code change (ledger close requires it)
  python3 tools/rca/codemap.py --check        # exit 1 when CODEMAP.md is stale
  python3 tools/rca/codemap.py --who wp05.replay        # importers, imports, tests, configs of one module
  python3 tools/rca/codemap.py --find "best_epoch"      # which modules/functions mention a symbol

Annotate modules in notes/codemap_notes.md under headings '## <module.dotted.name>' (role in the pipeline,
pitfalls, invariants, links to RCA lessons). Notes are yours; the structural part is regenerated.
"""

import argparse
import ast
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rca_common as C  # noqa: E402

SKIP_DIRS = {".git", "__pycache__", ".rca", "artifacts", ".claude", "node_modules", "graphify-out"}
CONFIG_RE = re.compile(r"configs/[\w.-]+\.(?:json|yaml|yml)")
ART_RE = re.compile(r"artifacts/[\w./{}-]+")
ENV_RE = re.compile(r"environ(?:\.get)?\(\s*['\"]([A-Z0-9_]+)['\"]|environ\[['\"]([A-Z0-9_]+)['\"]\]")
STAGES = [
    ("Release, labels, folds (locked WP01)", ["wp01"]),
    ("Descriptors, series, probes/controls (WP02)", ["wp02"]),
    ("Continuous-time factorial HMM core (WP03)", ["wp03"]),
    ("Frozen encoders + token adapters (WP04)", ["wp04"]),
    ("Causal replay, outages, fusion F0/F1, pilot suites (WP05)", ["wp05"]),
    ("Integrated streaming model, objectives, heads (WP06)", ["wp06"]),
    ("Source-development evaluation (WP07)", ["wp07", "wp07_repair"]),
    ("Final run: extract, freeze, train, jobs, score, diagnose, bag, references (WP09)", ["wp09"]),
    ("Ruche job scripts", ["slurm", "scripts"]),
    ("Tests", ["tests"]),
    ("RCA loop tools", ["tools"]),
]


def py_files(root):
    for p in sorted(root.rglob("*.py")):
        if not any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            yield p


def first_line(doc):
    return (doc or "").strip().splitlines()[0][:160] if doc and doc.strip() else ""


def sig(fn):
    a = fn.args
    names = [x.arg for x in a.posonlyargs + a.args] + ([f"*{a.vararg.arg}"] if a.vararg else []) + \
            [x.arg for x in a.kwonlyargs] + ([f"**{a.kwarg.arg}"] if a.kwarg else [])
    return f"{fn.name}({', '.join(names)})"


def analyse(root, p):
    rel = str(p.relative_to(root)).replace("\\", "/")
    mod = rel[:-3].replace("/", ".").removesuffix(".__init__")
    src = p.read_text(encoding="utf8", errors="replace")
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return dict(module=mod, path=rel, error=str(e))
    imports = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imports |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                parts = mod.split(".")[: -n.level] if not rel.endswith("__init__.py") else mod.split(".")[: len(mod.split(".")) - n.level + 1]
                base = ".".join(parts + ([base] if base else []))
                for a in n.names:
                    imports.add(f"{base}.{a.name}" if base else a.name)
            else:
                imports.add(base)
                for a in n.names:
                    imports.add(f"{base}.{a.name}")
    funcs, classes = [], []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append(dict(name=n.name, sig=sig(n), line=n.lineno, doc=first_line(ast.get_docstring(n))))
        elif isinstance(n, ast.ClassDef):
            meths = [dict(name=m.name, sig=sig(m), line=m.lineno, doc=first_line(ast.get_docstring(m)))
                     for m in n.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            classes.append(dict(name=n.name, line=n.lineno, doc=first_line(ast.get_docstring(n)),
                                bases=[ast.unparse(b) for b in n.bases], methods=meths))
    consts = [t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
              if isinstance(t, ast.Name) and t.id.isupper()]
    return dict(module=mod, path=rel, doc=first_line(ast.get_docstring(tree)), lines=src.count("\n") + 1,
                imports=sorted(imports), functions=funcs, classes=classes, constants=consts,
                entry_point="__main__" in src and "if __name__" in src,
                configs=sorted(set(CONFIG_RE.findall(src))), artifacts=sorted(set(ART_RE.findall(src)))[:12],
                env=sorted({a or b for a, b in ENV_RE.findall(src)}))


def build(root):
    mods = [analyse(root, p) for p in py_files(root)]
    names = {m["module"] for m in mods}
    for m in mods:
        internal = set()
        for imp in m.get("imports", []):
            parts = imp.split(".")
            for k in range(len(parts), 0, -1):
                cand = ".".join(parts[:k])
                if cand in names and cand != m["module"]:
                    internal.add(cand)
                    break
        m["internal_imports"] = sorted(internal)
    by = {m["module"]: m for m in mods}
    importers = defaultdict(set)
    for m in mods:
        for d in m["internal_imports"]:
            importers[d].add(m["module"])
    for m in mods:
        m["imported_by"] = sorted(importers[m["module"]])
        m["tests"] = sorted(x for x in importers[m["module"]] if x.startswith("tests"))
    shell = []
    for p in sorted(list(root.glob("slurm/*")) + list(root.glob("scripts/*")) + list(root.glob("tools/rca/*.sh"))
                    + list(root.glob("tools/rca/*.sbatch"))):
        if p.suffix in (".sh", ".sbatch", ".ps1"):
            txt = p.read_text(encoding="utf8", errors="replace")
            calls = sorted(set(re.findall(r"-m\s+([\w.]+)", txt)) | set(re.findall(r"(tools/rca/[\w.]+\.py)", txt)))
            head = next((ln.lstrip("# ").strip() for ln in txt.splitlines()[1:6] if ln.startswith("#") and not ln.startswith("#SBATCH")), "")
            parts = re.findall(r"--partition=(\S+)", txt)
            shell.append(dict(path=str(p.relative_to(root)), purpose=head[:160], calls=calls, partitions=sorted(set(parts))))
    configs = sorted(str(p.relative_to(root)) for p in root.glob("configs/*"))
    readers = {c: sorted(m["module"] for m in mods if c in m.get("configs", [])) for c in configs}
    struct = json.dumps([[m["module"], m.get("internal_imports"), [f["sig"] for f in m.get("functions", [])],
                          [[c["name"], [x["sig"] for x in c["methods"]]] for c in m.get("classes", [])]] for m in mods]
                        + [[s["path"], s["calls"]] for s in shell], sort_keys=True)
    return dict(modules=mods, shell=shell, config_readers=readers,
                structure_sha256=hashlib.sha256(struct.encode()).hexdigest())


def notes(root):
    p = root / "notes" / "codemap_notes.md"
    out, cur = {}, None
    if p.exists():
        for line in p.read_text(encoding="utf8").splitlines():
            m = re.match(r"^##\s+([\w.]+)\s*$", line)
            if m:
                cur = m.group(1)
                out[cur] = []
            elif cur:
                out[cur].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def render(cm, nts):
    L = ["# Code map: Project 14 HMM", "",
         f"> Generated by `tools/rca/codemap.py --write` (structure sha256 `{cm['structure_sha256'][:16]}`). "
         "Do not edit by hand: annotate modules in `notes/codemap_notes.md` (`## module.name`). "
         "Regenerate after every code change; `ledger.py close` refuses a stale map.", ""]
    if "_overview" in nts:
        L += ["## Curated overview", "", nts["_overview"], ""]
    mods = cm["modules"]
    L += ["## Folders and pipeline stages", "", "| stage | folder(s) | modules | lines | entry points |", "|---|---|---|---|---|"]
    for title, folders in STAGES:
        ms = [m for m in mods if m["path"].split("/")[0] in folders]
        sh = [s for s in cm["shell"] if s["path"].split("/")[0] in folders]
        if ms or sh:
            L.append(f"| {title} | {', '.join(f + '/' for f in folders)} | {len(ms) + len(sh)} | "
                     f"{sum(m.get('lines', 0) for m in ms)} | {', '.join(m['module'] for m in ms if m.get('entry_point'))[:300]} |")
    pk = defaultdict(set)
    for m in mods:
        a = m["module"].split(".")[0]
        for d in m["internal_imports"]:
            b = d.split(".")[0]
            if a != b and not a.startswith("tests"):
                pk[a].add(b)
    L += ["", "## Package dependency graph", "", "```mermaid", "graph LR"]
    for a in sorted(pk):
        for b in sorted(pk[a]):
            L.append(f"  {a} --> {b}")
    L += ["```", "", "## Job and shell scripts", "", "| script | purpose | calls | partitions |", "|---|---|---|---|"]
    for s in cm["shell"]:
        L.append(f"| {s['path']} | {s['purpose']} | {', '.join(s['calls'])} | {', '.join(s['partitions'])} |")
    L += ["", "## Config files and the modules that read them", ""]
    for c, r in cm["config_readers"].items():
        L.append(f"- `{c}`: {', '.join(r) or '(read indirectly, e.g. via wp09.train.P or a locked module)'}")
    L += ["", "## Modules", ""]
    for m in mods:
        if m.get("error"):
            L += [f"### {m['module']} (`{m['path']}`)", "", f"PARSE ERROR {m['error']}", ""]
            continue
        L += [f"### {m['module']} (`{m['path']}`, {m['lines']} lines{', CLI' if m['entry_point'] else ''})", ""]
        if m["doc"]:
            L.append(m["doc"])
        if m["module"] in nts:
            L += ["", "**Notes:** " + nts[m["module"]]]
        L.append("")
        if m["internal_imports"]:
            L.append(f"- imports: {', '.join(m['internal_imports'])}")
        if m["imported_by"]:
            L.append(f"- imported by: {', '.join(m['imported_by'])}")
        if m["configs"]:
            L.append(f"- configs: {', '.join(m['configs'])}")
        if m["artifacts"]:
            L.append(f"- artifacts: {', '.join(m['artifacts'])}")
        if m["env"]:
            L.append(f"- env: {', '.join(m['env'])}")
        for c in m["classes"]:
            L.append(f"- class `{c['name']}`({', '.join(c['bases'])}) L{c['line']}: {c['doc']}")
            for x in c["methods"][:25]:
                L.append(f"  - `{x['sig']}` L{x['line']}" + (f": {x['doc']}" if x["doc"] else ""))
        for f in m["functions"]:
            L.append(f"- `{f['sig']}` L{f['line']}" + (f": {f['doc']}" if f["doc"] else ""))
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--who")
    ap.add_argument("--find")
    a = ap.parse_args()
    root = C.root()
    cm = build(root)
    if a.check:
        old = C.load_json(root / ".rca" / "codemap.json") or {}
        md = (root / "CODEMAP.md")
        ok = old.get("structure_sha256") == cm["structure_sha256"] and md.exists() and cm["structure_sha256"][:16] in md.read_text(encoding="utf8")
        print("CODEMAP up to date" if ok else "CODEMAP STALE: run python3 tools/rca/codemap.py --write, update "
              "notes/codemap_notes.md for the modules you changed, and commit both")
        sys.exit(0 if ok else 1)
    if a.who:
        m = next((x for x in cm["modules"] if x["module"] == a.who), None)
        if not m:
            raise SystemExit("unknown module")
        print(json.dumps({k: m.get(k) for k in ("path", "doc", "internal_imports", "imported_by", "tests", "configs",
                                                "artifacts", "env")}, indent=1))
        print("functions:", [f["sig"] for f in m["functions"]])
        return
    if a.find:
        pat = re.compile(a.find)
        for p in py_files(root):
            for i, line in enumerate(p.read_text(encoding="utf8", errors="replace").splitlines(), 1):
                if pat.search(line):
                    print(f"{p.relative_to(root)}:{i}: {line.strip()[:140]}")
        return
    if a.write:
        (root / "CODEMAP.md").write_text(render(cm, notes(root)), encoding="utf8")
        C.save_json(root / ".rca" / "codemap.json", cm)
        print(f"wrote CODEMAP.md ({len(cm['modules'])} modules, {len(cm['shell'])} scripts) sha {cm['structure_sha256'][:16]}")
    else:
        print(f"{len(cm['modules'])} modules; structure sha {cm['structure_sha256'][:16]} (use --write)")


if __name__ == "__main__":
    main()
