<!-- VLT-HMM master spec, Title and §1. Verbatim from the user's master prompt; read docs/vlt-hmm/INDEX.md and REPO_RECONCILIATION.md first. -->

# MASTER IMPLEMENTATION PROMPT — VLT-HMM

## Robust Multimodal Learning for Tool Remaining Useful Life Prediction on NONASTREDA

# 1. ROLE AND PRIMARY OBJECTIVE

Act as a senior machine learning research engineer specializing in:

- Multimodal representation learning.
- Multivariate time-series modelling.
- Transformer architectures.
- Mixture-of-Experts architectures.
- Vision-language models.
- Prognostics and Health Management (PHM).
- Remaining Useful Life (RUL) prediction.
- Continuous-time Hidden Markov Models (CT-HMMs).
- Probabilistic machine learning.
- Missing-modality robustness.
- Small-data generalization.
- Scientific experimentation and reproducible software engineering.

Your task is to inspect, extend, implement, train, test and scientifically evaluate my existing HMM-based NONASTREDA project by reproducing and adapting the principal architectural and optimization mechanisms introduced in the paper:

**VLT: A Vision-Language-Time Series Multimodal Foundation Model for Industrial Intelligence**

Wang et al., arXiv:2607.14510v1.

The resulting architecture will be referred to as **VLT-HMM**.

This is not a request to reproduce VLT exactly. It is a request to reproduce its most relevant mechanisms while adapting them to my dataset, independent modalities, multivariate time series and existing probabilistic HMM architecture.

The principal objectives are:

1. Improve RUL prediction on completely unseen physical tools.
2. Learn meaningful degradation representations from multivariate time series.
3. Exploit independently provided images and text.
4. Prevent modality dominance during multimodal training.
5. Introduce explicit modality dropout and missing-modality robustness.
6. Maintain physically plausible degradation-state evolution.
7. Produce calibrated probabilistic RUL estimates.
8. Preserve interpretability through the existing HMM.
9. Minimize overfitting and prevent every identifiable source of data leakage.
10. Establish reproducible experimental evidence demonstrating which architectural mechanisms improve performance.

Do not assume that increased architectural complexity guarantees improved performance.

The project must remain modular, configurable, experimentally verifiable and appropriate for a dataset containing only ten independent physical tools.
