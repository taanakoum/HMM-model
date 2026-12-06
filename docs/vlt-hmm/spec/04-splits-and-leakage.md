<!-- VLT-HMM master spec, §6. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# 6. DATA SPLITTING AND GENERALIZATION PROTOCOL

The primary evaluation objective is generalization to completely unseen physical tools.

Randomly splitting individual observations or overlapping time-series windows into training and testing sets is prohibited for the primary experiment.

## 6.1 Initial development split

For debugging:

- Seven training tools.
- One validation tool.
- Two test tools.

The two test tools must remain untouched throughout debugging and model selection.

## 6.2 Final grouped evaluation

Use five-fold outer grouped cross-validation.

Partition the ten tools into five disjoint groups:

G_1,...,G_5,

with two tools per group.

For outer fold f:

Test tools = G_f.

Development tools = union of all G_k where k ≠ f.

Within the eight development tools, use four-fold grouped inner cross-validation:

- Six training tools.
- Two validation tools.

Select hyperparameters exclusively using inner validation performance.

After selection:

1. Reinitialize from an approved clean checkpoint.
2. Fit preprocessing on the eight development tools.
3. Retrain the selected configuration using the selected training schedule.
4. Evaluate on the two outer test tools.

Each physical tool must receive exactly one out-of-fold test prediction sequence.

## 6.3 Additional generalization experiment

Implement Leave-One-Tool-Out evaluation as an optional final comparison.

For each tool i:

- Hold out tool i.
- Perform grouped model selection within the other nine tools.
- Retrain the selected model using the development tools.
- Evaluate on tool i.

## 6.4 Mandatory leakage safeguards

The following operations must be restricted to the appropriate training partition:

- Normalization.
- Imputation fitting.
- Feature selection.
- PCA or dimensionality reduction.
- Temporal pretraining.
- Self-supervised learning.
- Adapter training.
- HMM parameter estimation.
- Target normalization.
- Hyperparameter selection.
- Reliability calibration.
- Early stopping.

Do not train PatchTST on all ten tools and then freeze it before splitting for multimodal training. This would contaminate the held-out evaluation.

External pretrained models may be reused across folds only if there is no known contamination from held-out NONASTREDA data.

Do not use the outer test performance to decide which architecture, hyperparameters or features to retain.

If a fixed holdout experiment and nested CV are both used, document their distinct roles and ensure the fixed holdout remains genuinely untouched whenever it is claimed as an independent evaluation.
