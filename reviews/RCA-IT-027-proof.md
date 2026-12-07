# RCA IT-027 proof: run crashed at result serialization (no metrics)

Run IT-027-proxy-3617ff7-1207-124541 (commit 3617ff7, stacked architecture F2w16s):
- **Tests passed:** 185 unit + 41 code tests.
- **Every one of the 20 inner fits crashed** after training, in `wp09/train.py:854` `write_json(tmp, result)`
  (wp01/acquire.py:23, `allow_nan=False`): `ValueError: Out of range float values are not JSON compliant: nan`.
  - Slurm array 3018162: elements _0 and _1 FAILED after 22 and 19 min.
  - Harvest 3018163 completed with an empty summary.
- **Cause:** `RidgeStack.params()` (wp09/stack.py) stores the usage_abs fallback and unknown-context scaler entries.
  These are NaN by design (the IT-027 test fix itself noted the NaN in params). The project's strict JSON writer
  refuses NaN.
  - The unit tests never serialized params with `allow_nan=False`.
- **Weights:** the `.pt` files are written before the JSON. All 20 neural weight sets are bit-identical
  (max |dw| = 0.0) to IT-023-proxy-93d06bf-1207-073430 F2w16.
  - So the neural part of F2w16s is exactly IT-023 F2w16. The IT-025 stack probe on those fits (natural view,
    pre-declared mean, p0.1, w0.5) gave 857.0 s, against 950.6 for the model alone and 920.8 for the ridge alone.
  - This is not a pipeline-scored number.
- **Decision:** inconclusive. The stack code is kept, and IT-028 fixes the serialization (NaN stored as null, decoded
  back to NaN) with a test that fails before the fix, then reruns the proxy.
- **GPU cost of the crashed run:** about 0.7 GPU-h.
