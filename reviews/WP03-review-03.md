# Independent WP03 confirmation review

**PASS for the WP03 CPU synthetic boundary.** The prefix-trained HMM improved all four registered endpoints. No material finding remains for this boundary.

| Informative cohort comparison | Difference, prefix model minus comparator |
|---|---:|
| Original held-out weighted objective versus initialization | −1.542267 |
| First-passage MAE versus training-only gamma usage prior | −83.437840 s |
| Conditional endpoint NLL versus gamma usage prior | −0.379123 nats |
| Conditional endpoint NLL versus original HMM on the same tools | −0.336349 nats |

The informative endpoint NLLs were 5.73500, 6.07135 and 6.11412 nats for the prefix model, original model and gamma prior. The prefix model improved on the original model in each seed. The original model also beat the gamma prior on these fresh cohorts. The paired original-model arm therefore matters when attributing an improvement to the added loss. The previous failed experiment and its reviews remain recorded.

## Scientific scope and controls

Contract §8 permits a tool-normalized composite over correlated prefixes. The training code keeps one terminal exact-density term per tool, averages the extra loss over each tool's strictly earlier observations, then averages over eligible tools. A one-observation trajectory has no extra term. The tested analytic gradient and unequal-length example agree with these denominators. The additional term has weight one, applies during training only, and uses causal filtered states. Both arms used the original §18.4 validation monitor, identical initial parameters, pairing, simulator and training settings.

The namespaced generator produces 1,344 distinct confirmation lifetimes across train, validation and test for the two scenarios and three seeds. None matched any of the 528 earlier synthetic lifetimes. Source inspection showed that all 12 selection checkpoints were frozen before the first confirmation test cohort was generated. The gamma parameters reproduced from training lifetimes. Both arms used identical validation and test trajectories. This establishes the local experiment's split implementation and artifact identity. Freeze hashes are local provenance.

On the independent-noise scenario, exact validation shuffling within each exposure risk set increased prefix-model NLL by 0.00923 nats and MAE by 0.10889 s relative to the same dynamics using survival alone. The noise arm's gain over a separate gamma lifetime family cannot establish a benefit from sensor noise. All 3,456 metric rows represent synthetic tools. Transfer to real tools, calibration on real endpoints and the value of promoting the composite to a production model remain open.

## Reviewer executions

All commands used the recorded CPU environment. Only the synthetic confirmation forecasts were examined.

| Command | Exit | Evidence |
|---|---:|---|
| `D:/Project14/.venv/Scripts/python.exe -B -m unittest discover -s tests -v` | 0 | 30 tests passed in 6.931 s |
| `D:/Project14/.venv/Scripts/python.exe -B -m unittest discover -s tests/acceptance -v` | 0 | 11 tests passed in 0.401 s |
| Reviewer Python probe piped to `D:/Project14/.venv/Scripts/python.exe -B -` | 0 | Verified all 12 weight digests and the freeze, regenerated all old and new cohorts, refit gamma from source endpoints, independently recomputed forecasts and controls |

The reviewer probe used saved weights to obtain the prior, emissions and generator, then used an independent row-vector SciPy filter, Gaussian densities, ordered matrix exponentials and a linear solve. It recomputed the terminal weighted objective, all selected validation monitors, validation within-age permutation expectations, the informative initialized objectives and all 3,456 exported metric values. The maximum absolute discrepancy was 1.14e-13. Training was already complete when the review began. Recorded confirmation runtime was 69.234 s wall, 111.5 process CPU seconds and zero GPU seconds.

| Verified artifact | SHA-256 |
|---|---|
| Registered protocol | `6e209457eb5a9694590298e2448822282d69a0def8d6653ce0cd38e8e19492f2` |
| Selection freeze | `89d196f12630a0a6d38cc2ea249960020fd1eef79c9b812b09c6b7f8fda8b81c` |
| Confirmation result | `8aafc87479769af7c8182cf37ffc57cfa260b8b4146cfffd9a475921bb44857f` |
| Per-tool results | `d2ac0989ac6a38fe584b64becc4fb603fd969a0ae3fcb2e6dcec34ee30b686c3` |
