# Label card: nonastreda-wear-v1

**Status:** the label set WP09 uses for Nonastreda.
- **Where it is set:** `configs/wp09.json` `label_set`, IT-000.
- **Recorded in:** DECISIONS.md (2026-12-07) and EXPERIMENT_REGISTRY.yaml (`wp09_wear_labels_nonastreda`).
- **Built and registered in:** `rca_analysis/tool_lab/LABEL_REGISTRATION.md` (sections 1, 10).
- **How WP09 reads it:** through `overlay/targets.non-gap-v1.json`, served by `wp09/paths.py` with the
  release's landmark rows.
- **Not yet included:** adding the passes after dulling as model inputs needs a WP01 release extension.
  They are used here only for the wear endpoint.

## What a label means

RUL at a pass end is the cutting time, in seconds, until the tool's flank wear first reaches the
threshold W. Unlike "first image labelled dulled", it is a measured physical criterion.
- **Thresholds:** 90, 110 and 130 µm. **110 µm is primary**: the median wear at which the dataset's
  experts declared "dulled" over the 8 outer-training tools was 111.6 µm.
- **Wear readings:** the expert-graded `flank_wear` in `raw/nonastreda/labels_reg.csv`, one per pass,
  for all 512 passes.
- **Smoothing:** a per-tool monotone power law, w = a + b (tau / 1000 s)^c, with b >= 0 and
  c in {0.5, 0.75, 1, 1.5, 2}.
  - It was chosen by the pre-registered reliability criterion: the median subsampling SD of T_110 is
    36 s for power, against 93 s for isotonic and 95 s for isotonic on a 3-point median.
  - The isotonic endpoint is stored beside it (`endpoint_iso_s`).
- **Crossing:** the first time the smoothed curve reaches W, interpolated linearly between passes. A
  tool is exact only if some raw reading reaches W; otherwise it is censored at its last pass.
  - At every threshold, all 10 tools are exact.
- **Clock:** the release's non-gap cutting clock, continued past the dulling declaration with native
  pass durations while the run/block sequence is contiguous. 1,536 landmarks = 512 passes x 3
  thresholds.

## Files

| file | content |
|---|---|
| targets.json | `landmarks` (event_id, tool, threshold, tau_s, rul_s, rul_valid, source = release or native-continuation) and `tails` (endpoint_s, endpoint_kind, endpoint_sd_s, endpoint_iso_s, max_reading_um) |
| wear.json | per pass: measured and smoothed wear |
| selection.json | the smoothing comparison behind the choice |
| provenance.json | release id, SHA-256 of labels_reg.csv and of the builder code |
| VERIFY.json | every check below, with its numbers |
| MANIFEST.json | SHA-256 of every file |

## Verification (all passed; VERIFY.json)

1. **Clock.**
   - Every release event carries the release's tau exactly.
   - The contiguous-step rule holds inside the release (maximum error 9e-13 s).
   - Every release event is present.
2. **Reproduction.** The builder's isotonic path reproduces the lab study's endpoints exactly (difference
   0 s).
3. **Invariants.**
   - rul_s = endpoint - tau, greater than 0;
   - events at or after the endpoint are invalid;
   - tau strictly increases;
   - no NaN;
   - event IDs are unique and correctly formatted.
4. **Determinism.** Two builds are byte-identical.
5. **Independent re-derivations.**
   - A hand-written PAV agrees with sklearn's isotonic fit to within 0 s.
   - A closed-form power fit agrees with the builder's least-squares fit to within 3e-12 s.
6. **Property tests (Hypothesis).**
   - PAV equals isotonic regression;
   - crossing is monotone in W;
   - the endpoint does not depend on row order;
   - isotonic endpoints ignore later readings at or above the fit;
   - a documented counterexample shows the power endpoint can depend on post-threshold readings.
7. **Downstream consistency.** On the isotonic alternative, every forecasting arm reproduces the
   framing study's numbers exactly.

## Uncertainty and known trade-offs

- **Label uncertainty.** The endpoint SD when 20 % of readings are deleted is 26-57 s per tool
  (`endpoint_sd_s`), against a typical pass of about 97 s.
- **Power-law costs, measured.**
  - It carries a local bias at the crossing of 4.2 µm on average (up to 6.8 µm), against about 0 for
    isotonic.
  - Its endpoints differ from isotonic by up to 351 s.
  - It depends on how long a tool ran past W: stopping 30 µm after W would move the endpoint by 82 s on
    average (up to 274 s).
- **Isotonic** is unbiased and immune to later readings at or above the fit, but 2.6x less stable to
  reading noise.
- Report results on both.

## Comparison with the current labels (first "dulled" image), W = 110 µm

| tool | current endpoint (s) | wear endpoint (s) | shift (s) |
|---|---:|---:|---:|
| T1 | 3,000 | 2,947 | -53 |
| T2 | 4,203 | 3,813 | -390 |
| T3 | 1,916 | 2,831 | +915 |
| T4 | 3,657 | 3,600 | -58 |
| T5 | 1,538 | 2,339 | +801 |
| T6 | 2,235 | 4,421 | +2,186 |
| T7 | 4,543 | 4,522 | -21 |
| T8 | 2,618 | 4,010 | +1,392 |
| T9 | 3,837 | 3,662 | -175 |
| T10 | 5,121 | 5,312 | +191 |

T6 and T8 were declared "dulled" at 76 and 65 µm and kept cutting to 143 and 179 µm. The current labels
end their lives 1,400-2,200 s early. Over the 8 outer-training tools, the lifetime CV is 0.17, against
0.25 for the current labels.

## Effect on forecasting (inner rotations, outer fold 0; results/LABELS_EVAL_REPORT.md)

| | power endpoints | isotonic endpoints |
|---|---:|---:|
| elapsed-time control (KM) | 609 s | 724 s |
| direct ridge on force | 742 s | 763 s |
| first passage with wear estimated from force | 844 s | 888 s |
| first passage with measured past wear | **363 s** | **379 s** |

The label is cleaner: controls and models both improve against the current labels' 942 s elapsed
control.
- **Label-free inputs still do not beat elapsed time.** This held for force, for the photo summary
  (addendum 9), and for frozen DINOv2 (addendum 10).
- **Measured wear does,** with C 0.73.
- The binding constraint is a wear estimate whose tool-level error stays below about 10 µm.
