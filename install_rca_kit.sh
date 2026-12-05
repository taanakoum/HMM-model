#!/bin/bash
# Installs the RCA kit into a clone of taanakoum/HMM-model:  bash install_rca_kit.sh <repo-dir>
# Copies the kit files (unless run from inside the repo), appends the .gitignore lines, sets permissions,
# builds the code map and initialises the ledger. Does not commit and does not touch the model code.
set -euo pipefail
kit="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "${1:-.}" && pwd)"
[ -f "$repo/configs/wp09.json" ] || { echo "$repo is not the HMM-model repository (configs/wp09.json missing)" >&2; exit 2; }
if [ "$kit" != "$repo" ]; then
    for p in CLAUDE.md PROMPT.md rca.config.json rca_search_space.json tools .claude notes; do
        cp -r "$kit/$p" "$repo/"
    done
    cp "$kit/README.md" "$repo/RCA_KIT_README.md"   # never overwrite the project's own README
fi
cd "$repo"
if ! grep -q "RCA loop (append" .gitignore 2>/dev/null; then cat "$kit/gitignore.rca" >> .gitignore; fi
chmod +x .claude/hooks/run.sh tools/rca/harvest_job.sh tools/install_external_skills.sh
find tools .claude -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true
CLAUDE_PROJECT_DIR="$repo" python3 tools/rca/codemap.py --write
[ -f .rca/ledger.json ] || CLAUDE_PROJECT_DIR="$repo" python3 tools/rca/ledger.py init
echo "Installed. Review rca.config.json (budgets, publish branch), then: git add -A && git commit -m 'Add RCA loop kit'"
echo "Start: claude --model opus   and paste PROMPT.md"
