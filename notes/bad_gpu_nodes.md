# Bad GPU nodes (excluded via SBATCH_EXCLUDE when staging; owner instruction 2026-12-08)

| node | first seen | run | evidence |
|---|---|---|---|
| ruche-gpu16 | 2026-12-08 12:22 | IT-001-proxy-d0664f2-1208-115153, IT-001-proxy-8a061cd-1208-115245 | all 16 fits: "CUDA error: unspecified launch failure" ~20 min into training (phase hmm), same node, same time; GPU check had passed |

Method: SBATCH_EXCLUDE set when calling stage.py has NO effect (ExcNodeList stays null; stage.py submits with its own environment). Working method: right after staging, while the train job is PENDING (Dependency), run `scontrol update JobId=<train job> ExcNodeList=<nodes>` and check with `scontrol show job <id> | grep ExcNodeList`.
| ruche-gpu13 | 2026-12-08 12:56 | IT-001-proxy-41a5a46-1208-122507, IT-001-proxy-ced0299-1208-122556 | "Unable to determine the device handle for GPU0: Unknown Error"; CUDA unknown error; BAD GPU NODE at job start |
