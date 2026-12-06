<!-- VLT-HMM spec addendum §46 (decided by the user on 2026-12-06). Takes precedence over §3.7, §7.5, §14 and §44 where it says so. -->

# 46. ADDENDUM — SYNTHETIC MAINTENANCE LOGS AS THE TEXT MODALITY K

## 46.1 Decision and rationale

On Nonastreda the existing "report text" is a sentence of per-axis force RMS ranges from the current force window.
It restates the force measurement, so it violates §3.7 (text must not be generated from the time series) and cannot
answer RQ5.

Decision: the text modality K becomes **synthetic maintenance logs**. Each log entry is written as a shop-floor
operator or maintenance technician would write it. It is relevant to tool condition, but it is **not entirely
derived from the time series**. Each entry combines four sources, and every sentence is tagged with its source:

| Segment | Tag | Content | Derived from |
|---|---|---|---|
| Process / schedule | `[process]` | shift, pass count, accumulated cutting time, passes and cutting time since the last inspection, planned checks | exposure clock and event counts (known to the shop) |
| Maintenance actions | `[maint]` | coolant top-up/concentration check, chip clearing, re-clamping, spindle warm-up, fixture cleaning, filter change, "no action" | a seeded stochastic process, independent of wear (realistic distractors) |
| Data / machine notes | `[data]` | "force channel Fy dropped out", "recording repeated from previous pass", "camera lens cleaned", "inspection photo retaken" | existing quality flags, copied-recording flags and availability (label-free metadata) |
| Operator perception | `[force]` | "cutting sounds rougher than at start", "slight chatter on exit", "feed felt normal" | causal force descriptors relative to the tool's own early-life reference, coarsely quantized, noisy, often omitted |

Optional variant K-v (ablation only): `[visual]` remarks at inspection events ("edge looks slightly dull", "no
visible chipping"), generated from a frozen label-free statistic of the photo taken at that event. This makes K
partially dependent on V. These sentences are withdrawn whenever V is hidden.

**Honest limit, to be stated in every report.** Synthetic logs cannot carry wear information that their sources do
not contain. Their only degradation signal comes from exposure (equivalent to the elapsed-life control) and from a
coarse, noisy reading of force. Results involving K therefore test the text pipeline, the fusion, robustness and
anti-dominance machinery under realistic, partly redundant and noisy text. They are **not** evidence that real
maintenance logs improve RUL. Label every K result "synthetic maintenance logs (simulated)". Report the main
conclusions both with K and without K.

## 46.2 Hard leakage rules for the generator (no exceptions)

Allowed inputs for the entry at event e of tool u: only fields of events ≤ e of tool u that are listed in the
generator's allowlist and verified label-free in the Milestone 1 audit:
- event index, event kind (pass / inspection), true cutting-time exposure τ and Δτ;
- photo-taken flag, force present / copied / quality flags, report-availability timestamps;
- the causal force descriptors of events ≤ e, used for `[force]` sentences only;
- the photo of the current event, for the optional `[visual]` sentences only.

Forbidden, by construction and by test:
- RUL, targets, endpoint or "dulled" status, any inspection outcome or label;
- final lifetime, the number of remaining events, the total number of events of the tool, any normalization by the
  tool's own lifetime;
- any future event;
- the tool id or anything identifying the tool (fixed per-tool phrasing, set names);
- fold or split membership;
- statistics fitted across tools (thresholds are fixed constants or the tool's own causal early-life reference: the
  median of its first 4 operations, using earlier operations only, exactly as wp02 descriptors and A1r do).

Consequences:
- The generator fits nothing, so the logs are fold-independent and can be generated once.
- The generator module must not import the release targets, `wp09.train.load_outer`, the labels, or any scoring
  code. A test enforces this with an import-graph check.
- No inspection outcome appears in any form, including absence patterns. Inspection entries always carry the same
  segment types whatever the tool's state, so the endpoint inspection cannot be recognized from its text.

## 46.3 Generation process (reproducible, auditable, template-based)

- Deterministic templates with paraphrase banks: at least 6 paraphrases per sentence type, abbreviations ("insp.",
  "cool.", "approx."), occasional typos and casing changes. No neural text generator; compute nodes are offline and
  templates are auditable.
- Seeds: `seed(entry) = hash(global_seed, tool_id, event_index)` is used only to draw randomness. The tool id never
  appears in the text, and the paraphrase choice is independent of the tool.
- Timing:
  - most entries are written at the pass end;
  - a fraction are written late (delay of 1–3 events); their availability timestamp is the write time, and their
    age is tracked (§7.3);
  - some passes have no entry (skip probability, default 0.25);
  - inspections always get an entry, with process, data and maint segments only, and visual in K-v.
- `[force]` sentences:
  - compute the ratio r = RMS(current pass) / RMS(causal reference) per axis from the existing 60-descriptor bank;
  - quantize log r into 5 coarse levels with fixed thresholds (±0.05, ±0.15 in log units);
  - add level noise: with probability 0.2 shift by ±1 level;
  - omit the sentence with probability 0.4;
  - phrase it as perception ("sounds", "feels", "looks like more effort"), never as numbers.
  Default force share: at most 1 `[force]` sentence per entry.
- `[maint]` events follow a Poisson process in cutting time (fixed rate constants), independent of wear and labels.
- `[process]` sentences may state exposure in rounded human units ("about 14 min of cutting so far", "3rd check
  today"). Rounding is to fixed steps. Never state exposure relative to the tool's lifetime.

## 46.4 Integration with the existing pipeline

- **Storage:** `artifacts/wp10-logs/<dataset>/<tool>.jsonl`, one record per entry: event index, write-event index,
  availability exposure, segments `[{tag, text}]`, generator version and config hash. Cache keys include the
  generator version. The logs are extraction-sensitive inputs: they enter the freeze.
- **Encoding:** Qwen3-Embedding-0.6B (pinned, frozen). Two products per entry:
  - a pooled 1024 vector, the baseline replacing the current report vector;
  - masked token states for the 4 semantic queries of §14.2, extracted from the last hidden layer.
  Segments are embedded per segment and as a whole entry.
- **Replay semantics (extends wp05.replay):**
  - a `[force]` segment is withdrawn whenever its force source is hidden (the existing report rule, now at segment
    level);
  - a `[visual]` segment is withdrawn whenever its photo is hidden;
  - `[process]`, `[maint]` and `[data]` segments survive temporal and visual dropout;
  - K-dropout removes the whole entry.
  Strict temporal removal (§12.4, §33) therefore removes exactly the force-derived text.
- **Freshness:** an entry is fresh evidence once, at its availability time. Afterwards it is historical context only
  (§7.4, §21.3).

## 46.5 Mandatory controls and diagnostics

| Variant | Content | Purpose |
|---|---|---|
| K-full | all segments (default) | main text modality |
| K-noforce | without `[force]` | text independent of T |
| K-v | + `[visual]` | optional, partly V-dependent |
| K-shuffled | entries permuted across tools and events within the training set, preserving timing statistics | negative control: any gain over K-null is leakage or overfitting |
| K-null | constant empty entries | no-text reference |

Required diagnostics:
- **Text independence:** ridge from K embeddings to the current force descriptors, fitted on fit tools and scored
  on inner validation tools. Report R² for K-full and K-noforce. K-noforce must be near the exposure-only baseline.
- **Text-only skill:** text-only RUL vs the elapsed-life control. K-noforce should approximately match elapsed life.
  Clearly beating it signals leakage: stop and audit.
- **Endpoint indistinguishability:** a classifier from inspection-entry embeddings to "final inspection or not",
  fitted on training tools, must be at chance on validation tools.
- **Prefix invariance:** the generator output for events ≤ e is identical whether it is given the tool's prefix or
  its full stream.

## 46.6 Tests (add to §39)

- Allowlist and import check: no forbidden field or module reachable from the generator.
- Determinism: same seed gives byte-identical logs. Prefix invariance as above.
- No tool identifier, digit pattern or set name of the tool appears in any text.
- Segment tags are complete. Replay withdraws `[force]` and `[visual]` exactly with their sources.
- Inspection entries have the same segment-type distribution for final and non-final inspections, on synthetic
  fixtures.
- K-shuffled and K-null are produced by the same code path.

## 46.7 Registration

Before the first use, register the change in DECISIONS.md: it replaces the report text and adds a simulated
modality. Bump the protocol version for VLT-HMM configurations only. WP09 and its results stay unchanged and keep
the original report text.
