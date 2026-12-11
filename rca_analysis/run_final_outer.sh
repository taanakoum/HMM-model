#!/bin/bash
# OWNER-RUN outer evaluation (reads outer-test refit files of the IT-003 arms; counted as an outer-test peek).
# Full A1rw-style metrics and figures per arm into docs/final/<arm>/, then the comparison and docs/final/FINAL_MODEL.md.
set -euo pipefail
cd "$(dirname "$0")/.."
source rca_analysis/final_env.sh
for arm in ${FINAL_ARMS//,/ }; do
  d=$(python3 -c "import sys; sys.path.insert(0, 'rca_analysis'); import a1rw_data as D; print(D.arm_dir(sys.argv[1]))" "$arm")
  mkdir -p docs/final/$d/fig
  echo "== $arm"
  REPORT_ARM=$arm REPORT_OUT=docs/final/$d python3 rca_analysis/a1rw_posthoc.py | grep -E "M0|M3 |chosen"
  REPORT_ARM=$arm REPORT_OUT=docs/final/$d python3 rca_analysis/a1rw_report.py | tail -3
done
python3 rca_analysis/final_compare.py all
python3 rca_analysis/final_writeup.py
