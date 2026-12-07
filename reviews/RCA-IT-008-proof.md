# RCA IT-008 (INSTRUMENTATION, Q-006): frozen-encoder probe

CPU smoke IT-008-smoke-9c62e31-1206-151916 at commit 9c62e31, 0 GPU-h. Tests: tests/unit 120 OK, including the 2 new
tests in tests/unit/test_encoder_probe.py (4 CUDA skips); tests/ 41 OK.

**Setup:**
- The 20 inner splits of IT-002-replay (inner tools only).
- A tool-balanced ridge with Scaler and PCA fitted on the fit tools.
- Mantis row coverage: 75% of labelled events have a force embedding.

**Best over the penalties 0.1 / 1 / 10 / 100:**

| inputs | RUL MAE (s) | life-fraction MAE |
|---|---|---|
| R: control design (context, tau, 36 descriptors) | 875 | 0.134 |
| D: 36 descriptors | 867 | 0.186 |
| M: frozen Mantis, PCA 8 | 871 | 0.172 |
| M: frozen Mantis, PCA 32 | 892 | 0.158 |
| RM: R + Mantis, PCA 8 | **841** | 0.142 |
| RM: R + Mantis, PCA 32 | 843 | **0.130** |

The reference model A1 scores 1005 s on the same rows.

## Reading
- Frozen Mantis embeddings are about as informative as the descriptors: RUL 871 vs 867, life fraction 0.158-0.172
  vs 0.186.
- They are modestly complementary: R + Mantis gains 34 s over R, below the 50 s bar set in the prediction.
- So the frozen encoder is not starved of signal, and nothing here supports an invariant exception for fine-tuning
  on about 8 tools. Fine-tuning is deprioritised (Q-006 path A ends here unless the user decides otherwise).
- Every linear probe on inputs the model already receives (841-892 s) beats the model (1005 s). H-014 is
  reinforced: the loss is in how the model learns from or generalises its inputs, not in the inputs or encoders.
