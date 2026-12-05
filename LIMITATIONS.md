# Limitations and open items (2026-11-27)

1. **Single seed.** At the user's request the final run trains seed 0 only (contract §9.1 asks for seeds 0–2). There is no seed-to-seed variability estimate. Adding seeds 1 and 2 later changes nothing else.
2. **Results pending.** No final fit has run. Extraction, freeze, training and collection run on Ruche (`RUCHE_RUNBOOK.md`). Outer-test scores stay sealed until a fresh reviewer writes `configs/wp09-unlock.json`.
3. **MATWI target is a proxy.** `remaining_recorded_operation` ends at very different wear levels (45–450 µm). Several sets have dead or clipped force channels (Set03 force, Fz in Sets 04/05/06/10/11). Learned sensor models were worse than a constant predictor in development.
4. **Small samples and historical exposure.** 10 and 17 physical units. The outer-fold-0 development tools have been studied repeatedly. Bootstrap intervals are descriptive.
5. **Approximate calibration.** Interval scale and warning thresholds are fitted on inner models' out-of-fold forecasts and applied to the refit model.
6. **Not in this run:** Nonastreda recorded-only clock sensitivity, the small-GRU control, A3/Chronos-2, GPU work (WP08 not justified), and E1–E4 feature extensions (not admitted).
7. **Unknown measurement properties.** Sensor rails, Nonastreda timestamp-gap quality and MATWI Set01 speed/feed remain explicitly unknown.
8. **External drift.** The 101 quarantined historical checkpoints under `RUL Model/runs` are gone. Their audit test is archived.
