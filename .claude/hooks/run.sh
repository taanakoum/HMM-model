#!/bin/bash
# Runs one RCA hook with whichever Python 3 exists (system python3 on the Ruche login node, python elsewhere).
# A missing script or interpreter never blocks Claude Code (exit 0); hooks deny only on purpose (exit 2).
dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
script="$dir/$1"
[ -f "$script" ] || exit 0
for py in python3 python; do
    if command -v "$py" >/dev/null 2>&1 && "$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' 2>/dev/null; then
        exec "$py" "$script"
    fi
done
exit 0
