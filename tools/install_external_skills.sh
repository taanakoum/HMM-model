#!/bin/bash
# Imports vetted external skills into .claude/skills/ (run by the USER on the Ruche login node, from the repo root).
# Each imported skill must then be reviewed by the agent against CLAUDE.md (skill-forge skill ->
# notes/external_skills_review.md). Project rules always win over imported skills.
#   bash tools/install_external_skills.sh            # obra/superpowers debugging + verification skills
#   bash tools/install_external_skills.sh --list-kdense   # list K-Dense scientific skills to choose from (no install)
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
want=(systematic-debugging verification-before-completion root-cause-tracing)
git clone --depth 1 -q https://github.com/obra/superpowers "$tmp/superpowers"
for s in "${want[@]}"; do
    src=$(find "$tmp/superpowers" -type d -path "*/$s" | head -n 1)
    if [ -n "$src" ] && [ -f "$src/SKILL.md" ]; then
        dst=".claude/skills/ext-$s"
        rm -rf "$dst"; mkdir -p "$dst"; cp -r "$src"/. "$dst"/
        sed -i "0,/^name:.*/s//name: ext-$s/" "$dst/SKILL.md"
        echo "imported $s -> $dst"
    else
        echo "not found in obra/superpowers: $s (skipped)"
    fi
done
if [ "${1:-}" = "--list-kdense" ]; then
    git clone --depth 1 -q https://github.com/K-Dense-AI/scientific-agent-skills "$tmp/kdense"
    find "$tmp/kdense" -name SKILL.md -path "*skills*" | sed "s#$tmp/kdense/##" | sort | head -200
    echo "Copy a chosen folder to .claude/skills/ext-<name>/ by hand, then have the agent review it."
fi
echo "Now ask Claude Code: 'Review the imported ext-* skills against CLAUDE.md (skill-forge skill).'"
