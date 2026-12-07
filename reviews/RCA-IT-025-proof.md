# RCA IT-025 (ARCHITECTURE, H-014): stacking discriminator

**Run:** IT-025-smoke-23286be-1207-092642 (CPU, 0 GPU-h).
- Tests: tests/unit 178 OK (including the 4 new tests in tests/unit/test_stack_probe.py); tests/ 41 OK.
- **Output:** artifacts/wp09/score/stack_probe.json.
- **Inputs:** label-free reference extracts of saved inner fits (notes/data/it025_*_inner.json); labels read only
  inside the job.
- **Ridge:** the registered control's usage_abs design, tool-balanced, fitted on each inner fit's fit tools only.
- **Weight:** w = 0.5, pre-declared; nothing tuned on validation tools.

| fit set (inner OOF, equal-tool, natural view) | model | ridge p0.1 | **stack w0.5** | vs best of two | tools better vs model / vs A1 | bootstrap 95% CI vs model |
|---|---|---|---|---|---|---|
| IT-000 A0 | 926.4 | 920.8 | **868.8** | −52 | 7/10 / 7/10 | [−120, +11] |
| IT-002 A1 | 1004.9 | 920.8 | **885.7** | −35 | 8/10 / 8/10 | [−201, −29] |
| IT-022 F2w16 | 932.6 | 920.8 | **854.9** | −66 | 7/10 / 7/10 | [−180, +9] |
| IT-023 F2w16 | 950.6 | 920.8 | **857.0** | −64 | 7/10 / 7/10 | [−199, −4] |

Secondary readouts, not decision values: penalty 1.0 gives F2w16 841/850; median readout + p0.1 gives 831/843.

**Reading:**
- Prediction TRUE on 4/4 fit sets: the stack is at least 35 s below both components.
- The F2w16 stack is about 148-150 s below the A1 reference 1005 (MDE 105.6), and 64-66 s below the registered A0
  model (926).
- The neural model and the ridge make different errors, so an equal-weight combination cancels part of each. This
  supports H-014: the network overfits 5 fit tools, and a strongly regularised linear model keeps signal it loses.

**Decision:** discriminator done (instrumentation kept). The next iteration builds the stack into the model's forecast:
a closed-form ridge on the fit tools inside the fit, blended 50/50 into the neural point forecast.
