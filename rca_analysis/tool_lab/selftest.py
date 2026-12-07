"""Run the lab self-tests without a test runner: python -m rca_analysis.tool_lab.selftest

(The repository's guard hook reserves pytest for staged jobs on Ruche; on the laptop either this runner
or `pytest rca_analysis/tool_lab/tests`, typed by you, runs the same functions.)
"""

import importlib
import sys
import time
import traceback

from .tests import Skip

MODULES = ("rca_analysis.tool_lab.tests.test_lab", "rca_analysis.tool_lab.tests.test_properties",
           "rca_analysis.tool_lab.tests.test_framing", "rca_analysis.tool_lab.tests.test_labels")


def main():
    counts = dict(passed=0, failed=0, skipped=0)
    for name in MODULES:
        mod = importlib.import_module(name)
        for fn in [getattr(mod, f) for f in dir(mod) if f.startswith("test_")]:
            t0 = time.monotonic()
            try:
                fn()
                status = "passed"
            except Skip as e:
                status = f"skipped ({e})"
            except Exception:  # noqa: BLE001
                status = "failed"
                traceback.print_exc()
            counts[status.split()[0]] += 1
            print(f"{status.split()[0].upper():7s} {name.rsplit('.', 1)[1]}::{fn.__name__} "
                  f"({time.monotonic() - t0:.1f} s){'' if status in ('passed', 'failed') else ' ' + status[8:]}",
                  flush=True)
    print(counts)
    sys.exit(1 if counts["failed"] else 0)


if __name__ == "__main__":
    main()
