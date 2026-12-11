#!/bin/bash
# IT-005 protocol v8 inner-only evaluation (never opens refit files): per-arm post hoc (M3 etc.) into docs/v8/<arm>,
# the v8 inner comparison, and the paired stage comparison vs the same-folds A1rw.
set -euo pipefail
cd "$(dirname "$0")/.."
source rca_analysis/v8_env.sh
for arm in A1rw A1rwW A1rwWF; do
  mkdir -p docs/v8/$arm/fig
  echo "== $arm"
  INNER_ONLY=1 REPORT_ARM=$arm REPORT_OUT=docs/v8/$arm python3 rca_analysis/a1rw_posthoc.py | grep -E "M0|M3 |chosen"
done
python3 rca_analysis/v8_compare.py
FINAL_BASE=docs/v8/A1rw FINAL_DIR=docs/v8 FINAL_ARMS=A1rwW,A1rwWF python3 rca_analysis/final_compare.py inner
