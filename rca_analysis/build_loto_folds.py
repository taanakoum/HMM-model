"""Build the leave-one-tool-out fold file for Nonastreda (owner's decision 2026-12-09, RCA IT-004).

Outer: one fold per tool (test = that tool, train = the other 9), ordered as the tools in a fixed sha256 cycle.
Inner: 4 rotations per outer fold (wp09/score.py and tools/rca/metrics.py fix the count at 4), each validating ONE
tool: the 4 tools that follow the test tool in the cycle. Every tool is validated exactly 4 times over the 10
outer folds and never in its own fold. The monitor (wp09.train.roles_split) is drawn from the remaining tools,
so every inner fit trains on 7 tools (the release's 5x2 folds: 5).

  python3 rca_analysis/build_loto_folds.py   ->  labelsets/nonastreda-loto-v1/folds.json (+ sha256 printed)
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def build(tools):
    cycle = sorted(tools, key=lambda u: hashlib.sha256(f"p14-loto-v1|{u}".encode()).digest())
    n = len(cycle)
    folds = []
    for i, u in enumerate(cycle):
        val = [cycle[(i + j) % n] for j in range(1, 5)]
        train = sorted(set(cycle) - {u})
        folds.append(dict(fold=i, train=train, test=[u],
                          inner=[dict(train=sorted(set(train) - {v}), validation=[v]) for v in val]))
    return folds


def check(folds, tools):
    assert sorted(u for f in folds for u in f["test"]) == sorted(tools)
    count = {u: 0 for u in tools}
    for f in folds:
        assert set(f["train"]) | set(f["test"]) == set(tools) and not set(f["train"]) & set(f["test"])
        assert len(f["inner"]) == 4
        for r in f["inner"]:
            assert len(r["validation"]) == 1 and set(r["validation"]) <= set(f["train"])
            count[r["validation"][0]] += 1
    assert set(count.values()) == {4}, count


def main():
    from wp02.data import Release
    from wp09.paths import _RELEASE_READ
    release = _RELEASE_READ(Release(), "nonastreda/folds.json")
    tools = sorted({u for f in release for u in f["test"]})
    folds = build(tools)
    check(folds, tools)
    out = ROOT / "labelsets/nonastreda-loto-v1/folds.json"
    out.write_text(json.dumps(dict(content=folds, source="rca_analysis/build_loto_folds.py",
                                   decision="owner 2026-12-09: leave one tool out at both levels"), indent=1) + "\n")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    for f in folds:
        print(f["fold"], "test", f["test"], "inner validation", [r["validation"][0] for r in f["inner"]])


if __name__ == "__main__":
    main()
