#!/bin/bash
# Inner-only evaluation of the IT-003 arms (never opens outer-test refit files): post-hoc M3 on inner OOF and the
# selection table. Usage: rca_analysis/run_final_inner.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source rca_analysis/final_env.sh
for arm in ${FINAL_ARMS//,/ }; do
  d=$(python3 -c "import sys; sys.path.insert(0, 'rca_analysis'); import a1rw_data as D; print(D.arm_dir(sys.argv[1]))" "$arm")
  mkdir -p docs/final/$d/fig
  echo "== $arm"
  INNER_ONLY=1 REPORT_ARM=$arm REPORT_OUT=docs/final/$d python3 rca_analysis/a1rw_posthoc.py | grep -E "M0|M3 |chosen"
done
python3 rca_analysis/final_compare.py inner
