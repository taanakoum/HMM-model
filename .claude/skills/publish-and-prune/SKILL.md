---
name: publish-and-prune
description: Publish fully validated Project 14 changes to GitHub (one clean commit per accepted iteration, owner identity, no AI attribution) and delete run data that no longer matters while keeping references, summary tables and reporting data. Use right after closing an accepted iteration and after every closed iteration for pruning.
---

# Publish

`python3 tools/rca/publish.py [--dry-run]` after `ledger.py close --decision accepted`. It refuses unless: evaluation
IMPROVED, reviewer APPROVE, candidate tests job passed, leakage audit and causality probe ok, guard_tests clean, no
uncommitted pipeline change, git identity set, no file > 5 MB or run output staged. It commits the ledger and
summaries locally, then pushes ONE commit whose tree is HEAD's tree on top of `origin/<git.publish_branch>`
(rca-loop by default, created from main). Rejected attempts and their reverts stay only in the local history.
Commit messages never contain AI co-author or "generated with" lines (settings attribution off, hooks refuse them).
Raw `git push` is blocked. Non-behavioural iterations (baseline, calibration) may be published with `--record`.

# Prune

`python3 tools/rca/prune.py` (dry run) then `--apply`. Keeps: active runs, open-iteration runs, baseline, cache
source, milestones, current references, calibration anchors, unfinished searches. Deletes the other run snapshots on
$WORKDIR after copying harvest/leakage/inner score/diagnostics into `.rca/runs/<id>/keep/` and writing
`pruned_manifest.json` (path, size, sha256 of result JSONs). The ledger summaries (metrics with per-tool tables,
timeline, errors) are never deleted: they are the report.
`prune.py --repo` lists repository hygiene items (tracked __pycache__/.pyc, big files); clean them only in an
INSTRUMENTATION iteration, never touching reviews/, status/, DECISIONS.md, RESULTS.md or the release.
Nothing on Ruche is backed up: published summaries on GitHub are the durable record.
