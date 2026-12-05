# Independent WP03 boundary review 01

**Recommendation: FAIL.** The registered learning gate failed as reported. A separate numerical defect also prevents acceptance of the current core. The reviewer inspected the package code, tests, frozen protocol, both run records and checkpoints. The review used only synthetic forecast scores.

## Findings

1. **High — finite endpoint probabilities reported as impossible.** For a chain with four transient stages, unit advance rates per 100 s and one absorbing state, start in the first stage. At a positive exposure of (10^{-8}) s, the exact endpoint log density should be −75.4744824451 and the log probability of absorption in the interval should be −95.2814575502. Both are readily representable in float64. The single-generator calls to `tail_factor` returned negative infinity in both cases. Matrix-exponential approximations accurate in matrix norm can omit small multijump probabilities completely. The check used Poisson log mass for exactly three jumps and log survival beyond three jumps as independent references. At 100 s the two implementations agree. Repair short-interval multijump propagation, test scalar and batched behavior, preserve genuine structural zeros at zero exposure, and obtain fresh review after the change.
2. **High — registered scientific criterion failed.** Equal-tool informative mean endpoint NLL was 6.14400834 versus 6.11336148 for the training-only gamma forecast. The positive HMM-minus-usage difference of 0.03064686 nats misses the lower-is-better criterion. The HMM improved MAE by 74.92966 s and improved its fitting objective by 1.59640. The original and replay outcomes agree. The observed gate failure is supported independently of the small-gap defect. No evidence shows that repairing the defect will change the learning outcome.
3. **Minor — result-row schema.** The wide per-tool CSV identifies score arms and metrics in column names, but omits the explicit fold, arm and metric fields required by §22 and shares one units string across the scores. Label the synthetic holdout explicitly, distinguish the two prediction arms and give each metric its units. The stored values and the gate calculation are recoverable.

## Independent checks

| Command | Exit | Result |
|---|---:|---|
| `D:/Project14/.venv/Scripts/python.exe -B -m unittest discover -s tests -v` | 0 | 27 tests passed in 5.110 s |
| `D:/Project14/.venv/Scripts/python.exe -B -m unittest discover -s tests/acceptance -v` | 0 | 10 tests passed in 0.276 s |
| Read-only Python probe piped to `D:/Project14/.venv/Scripts/python.exe -B -` | 0 | Checked all 29 ledger hashes, called the SciPy audit on all six synthetic test cohorts and reproduced all 240 tool rows, then calculated the independent four-stage Erlang expectations |

The diagnostic process exited successfully after printing the numerical discrepancy. For reproduction, form the five-state generator with `Q[i,i]=-1` and `Q[i,i+1]=1` for the four transient rows. Evaluate `tail_factor(Q,"exact",gap_s=1e-8)[0]` and `tail_factor(Q,"interval",lower_s=0,upper_s=1e-8)[0]`. Compare to `scipy.stats.poisson.logpmf(3,1e-10)-log(100)` and `scipy.stats.poisson.logsf(3,1e-10)`.

The pilot uses separate RNG streams for training, selection and testing. The gamma comparator uses training lifetimes. The HMM training objective contains one final exact-tail factor per trajectory. The shuffled control averages pairings inside each validation exposure risk set and retains the same fitted dynamics for its comparator. The informative and independent-noise results are identifiable by scenario and seed. The run used CPU only. The verified numerical suite supports the tested filtering, smoothing and schedule examples at their tested exposures.

## Reviewed identities

| File | SHA-256 |
|---|---|
| Pre-review WP03 status | `0b4c51e573a662e5101fa3ea16cc4fc0154d5a9d4711afba6201986880b2c6b8` |
| Frozen configuration | `8e147c08a06d451ec82cf697780ab4ef19a56a0182cc55f3646f607271012bfa` |
| Original pilot | `dd7ce792fa7c46d15e22be2a0ed73780f43c5a6efeb62e83671362441bee638e` |
| Checkpoint replay | `4c0a74ce97f83ef6a5f4b49b0cd008452f37ade1c0d9b390481b6266a30478c8` |

Keep this failed result and its criteria in the ledger. A future scientific claim requires a separately registered evaluation with untouched cohorts. WP03 has not earned boundary approval.
