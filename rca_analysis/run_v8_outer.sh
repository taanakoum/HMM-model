#!/bin/bash
# IT-005 protocol v8 OUTER evaluation (reads outer-test refit files: a counted test peek; owner-authorised 2026-12-09,
# run only after the inner choice is recorded in the ledger). Full A1rw-style metrics and figures per arm into
# docs/v8/<arm>/, then the paired comparison against the same-folds A1rw.
set -euo pipefail
cd "$(dirname "$0")/.."
source rca_analysis/v8_env.sh
for arm in A1rw A1rwW A1rwWF; do
  mkdir -p docs/v8/$arm/fig
  echo "== $arm"
  REPORT_ARM=$arm REPORT_OUT=docs/v8/$arm python3 rca_analysis/a1rw_posthoc.py | grep -E "M0|M3 |chosen"
  REPORT_ARM=$arm REPORT_OUT=docs/v8/$arm python3 rca_analysis/a1rw_report.py | tail -3
done
FINAL_BASE=docs/v8/A1rw FINAL_DIR=docs/v8 FINAL_ARMS=A1rwW,A1rwWF python3 rca_analysis/final_compare.py all
