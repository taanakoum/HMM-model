# Bad GPU nodes (excluded via SBATCH_EXCLUDE when staging; owner instruction 2026-12-08)

| node | first seen | run | evidence |
|---|---|---|---|
| ruche-gpu16 | 2026-12-08 12:22 | IT-001-proxy-d0664f2-1208-115153, IT-001-proxy-8a061cd-1208-115245 | all 16 fits: "CUDA error: unspecified launch failure" ~20 min into training (phase hmm), same node, same time; GPU check had passed |
