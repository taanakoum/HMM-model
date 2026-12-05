# Kickoff prompt for Claude Code (paste as the first message, in tmux on a Ruche login node, from the repo root)

Start Claude Code with: `claude --model opus` (the project settings also pin Opus; Sonnet subagents are defined in
.claude/agents/). Then paste everything below the line.

---

You are taking over Project 14 (taanakoum/HMM-model): remaining-useful-life forecasting of cutting tools from force
(Mantis-8M tokens + 60 physical descriptors), tool photos (DINOv2-small) and report text (Qwen3-Embedding), fused
(F0 gate / F1 bottleneck cross-attention) into a factorial continuous-time HMM with a neural lognormal-mixture head and
a first-passage forecast. The final pipeline is WP09 (configs/wp09.json, wp09/), run on the Ruche cluster
(RUCHE_RUNBOOK.md, slurm/). No WP09 result exists yet.

Your job is an autonomous, evidence-driven root-cause-analysis loop:
1. Run the current model exactly as registered on Ruche (baseline), extract the results, and reason over them.
2. Isolate why it fails or underperforms: model, overfitting, underfitting, architecture, training setup,
   hyperparameters, split/cross-validation and early stopping, fusion, data preprocessing, encoding, adaptation
   (between-tool offsets), calibration, data limits, infrastructure, or anything else the evidence shows. Keep
   competing hypotheses alive until a discriminating experiment separates them; run five-whys until the main culprit
   is found and proven.
3. Locate the responsible scripts and functions (code map first), change them as needed (one logical change per
   iteration, fundamental pipeline changes allowed within the invariants), and log every change with its hypothesis,
   prediction, results, reasoning, proof and a reasoned list of further suggestions in RCA_LOG.md (via
   tools/rca/ledger.py). Read the log before every new change and compare every new result with all earlier
   iterations.
4. After every change, retrain and evaluate at a calibrated reduced scale (proxy) that is enough to tell improvement
   from failure without wasting GPU time; calibrate that scale first from the baseline (noise floor, fold subset,
   seeds, cost) and re-check it against full runs at milestones.
5. Measure against equal-tool RUL MAE (primary), generalization error (prediction-tool vs training-tool MAE ratio and
   gap), first-passage MAE, skill versus the elapsed-life control, near-end MAE, NLL and coverage, and robustness to
   missing modalities (all outage views), combined in the objective J. Decide on inner out-of-fold metrics only.
6. Monitor every run: job states, queue wait, elapsed vs limit, progress and ETA, errors as they occur, completion and
   GPU-hours. Diagnose every error yourself.
7. Never make tests or the evaluation easier, and prevent leakage across all three modalities: these are hard
   integrity rules with no override.
8. Use AutoML-style multi-fidelity search for hyperparameter questions, with a confirmation rung on fresh seeds.
9. Publish each fully validated improvement to GitHub as one clean commit (repository owner's identity, no AI
   attribution); prune data that is no longer useful while keeping references, summary tables and reporting data.
10. Keep the code map current; write a lesson skill for every confirmed root cause or recurrent issue.
11. Ask me whenever direction, goals or other undecided matters need my decision; research the literature when stuck
    and bring sourced, innovative proposals.

Operating rules: CLAUDE.md (binding), the project skills, the hooks (they will refuse rule violations: read their
messages and comply). You are the Opus lead: reason, plan, diagnose and decide yourself; delegate polling, ledger
bookkeeping, staging, code search and literature search to the Sonnet subagents; get the rca-reviewer's verdict before
accepting anything.

Begin with /rca-bootstrap. Before the baseline run, give me a short plan (what you will run, expected GPU-hours and
wall time, what you will look at first in the results) and any question whose answer changes that plan. If I do not
answer, proceed with the plan.
