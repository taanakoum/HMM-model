---
name: automl-search
description: Run AutoML-style multi-fidelity searches (successive halving with a confirmation rung) over the user-approved hyperparameter space of the Project 14 model, efficiently and without selection bias. Use for HYPERPARAMETERS / TRAINING_SETUP questions with more than two candidate values.
---

# AutoML search

Space: `rca_search_space.json` (protected; the user approves it). Keys are dotted configs/wp09.json paths
(learning rates per module group, patience, warmup, tools_per_update, phase ceilings). Evaluation keys are never
searchable.

Procedure
1. Open an iteration (class HYPERPARAMETERS or TRAINING_SETUP) whose hypothesis says why the parameter matters (for
   example "hmm hits its ceiling in 60% of fits: hmm lr or ceiling too low").
2. Prefer a *targeted* space: restrict to the keys the hypothesis names (copy the space into a note and explain).
   The tool samples all listed keys; for a targeted search ask the user to approve a narrowed rca_search_space.json.
3. `python3 tools/rca/search.py new --name S<k> --n 9` (incumbent c0 included), then `launch`. Rung 0 = smoke
   (2 inner fits), rung 1 = calibrated proxy, rung 2 = confirm (proxy scope on fresh seeds, incumbent rerun).
4. Monitor (run-monitor), then `search.py promote --name S<k>`: candidates are ranked by objective J; integrity
   failures or failed fits drop out; top 1/eta survive. Repeat launch/promote.
5. Confirm rung: compare.py on fresh seeds vs the incumbent. Only IMPROVED winners proceed: commit the exact values,
   DECISIONS.md entry, proxy run on the commit, evaluate, review, close.
6. Record the whole search (candidates, J per rung, dropped reasons) in the iteration notes; losers are negative
   evidence for the root-cause board.

Efficiency and reliability
- Overlay-only candidates reuse the commit's passing test suite (`--no-tests`) and the shared caches.
- Budget caps apply per run and per day; sizes: 9 x 2 + 3 x proxy + 2 x confirm.
- The winner's curse is real with 10 tools: never skip the confirm rung; never select by outer test.
