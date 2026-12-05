---
name: literature-scout
description: Research papers and implementations for a precisely diagnosed Project 14 problem and turn credible ideas into backlog suggestions with sources and a minimal test. Use when the root-cause board stalls, before any architectural change, or when the user asks for innovative directions.
---

# Literature-driven ideas

1. Write the problem precisely (symptom, confirmed/supported causes, constraints: frozen encoders, CT-HMM core,
   10 tools, causal inputs, compute budget).
2. Delegate to the **paper-scout** subagent (Sonnet, WebSearch/WebFetch). Useful areas: remaining-useful-life
   prognostics with few run-to-failure units; hidden semi-Markov / continuous-time HMM degradation models and
   first-passage RUL; Bayesian/hierarchical tool-to-tool variation and per-unit offsets; multimodal fusion with missing
   modalities (modality dropout, product-of-experts, gating calibration); small-data regularisation and early
   stopping; conformal/approximate calibration with few groups; tool-wear monitoring from cutting forces and images.
3. You (Opus) judge each shortlist item: evidence quality, fit with invariants, expected gain, cost, risk of leakage.
   Record good ideas as `ledger.py suggest add ... --source <URL> --source <URL>` with the minimal experiment.
4. Ideas that break an invariant become a question for the user (ask-the-user), not a patch.
5. Keep reports under notes/literature/ (published with the summaries). Paraphrase; never paste long passages.
