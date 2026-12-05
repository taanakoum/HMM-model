# Independent WP04 boundary review

**Recommendation — PASS for the WP04 CPU encoder and cache boundary.** All three selected checkpoints produced the expected representations on the source specimens. The implemented adapter and cache contracts passed the reviewed masking, missingness, provenance and corruption checks. I found no blocking or major issue.

I read the WP04 requirements in §§4, 11, 12, 16, 17 and 20, the encoder contract, configuration, status ledger, extraction code, scaler, adapters, cache and tests. I checked the source acquisitions, active manifest and stored arrays. Both T1 and Set01 belong to the outer-fold-0 training partition. Their first available force and inspection events matched the recorded source IDs and hashes. I used no outer scores, support labels, model fitting or GPU.

## Independent reproduction

| Command actually run | Exit | Result |
|---|---:|---|
| `D:/Project14/.venv/Scripts/python.exe -B -m unittest discover -s tests -v` | 0 | 34 passed in 10.340 s |
| `D:/Project14/.venv/Scripts/python.exe -B -m unittest discover -s tests/acceptance -v` | 0 | 13 passed in 8.752 s |
| Read-only PowerShell here-string piped to `D:/Project14/.venv/Scripts/python.exe -B -` | 0 | Verified all 35 indexed file hashes, fold membership, raw event selection, and direct encoder replays below |

I read the original MAT cell for T1 and the native timestamped CSV for Set01, used the audited trim for T1, checked uniform real sample spacing on Set01, and sliced complete 512-point chunks backward from the available endpoint. I grouped their midpoints into the four physical bins without the implementation's grid or pooling helpers. The per-axis counts were 4/4/4/4 on T1 and 6/7/6/7 on Set01. The largest absolute deviations between direct Mantis forward averages for the oldest Fx bin and the stored vectors were 3.82e-6 and zero, respectively. The suite separately covers absent channels, gaps, short prefixes and suffix poisoning.

For Set01 I read the source JPEG, reconstructed the expanded 688-pixel square from the producer ROI, performed bicubic resize and center crop, normalized pixels and ran the pinned DINO model. Direct row-major means of the eight patch rectangles plus CLS agreed with every stored coordinate within 1.44e-6. A separate unpadded pass of the pinned Qwen model on the full three-axis report, followed by direct selection of its final hidden position and NumPy L2 normalization, reproduced its 1,024 cached coordinates exactly.

I checked that fixed Mantis configuration buffers are supplied explicitly while the full state dictionary is loaded strictly. The frozen wrapper retains eval state after a training-mode request. The per-modality cache identities carry source event, masks, policy, scopes, checkpoint and preprocessing identities. The adapter's physical-channel gating also suppresses derived pair fields. Validation covers atomic interrupted writes, conflicting outputs, changed keys and corrupt payloads.

## Identities and limits

| Reviewed file | SHA-256 |
|---|---|
| Pre-review status/WP04.json | `f638b3ecaec57fe3f889669d901e87306aa0e25e009a71ecb85114760460ffc1` |
| configs/wp04.json | `89808599244ace7d7738c55c3b9084510b84f61aea35f51f791463d7676fd4c8` |
| artifacts/wp04/acceptance.json | `476d4d6c52b7af17f65b61162cc09d28ed5eae99be3521be140f611d2867c5f6` |

The 22 active cache records come from two physical tools. They establish extraction correctness on those inputs. Broader camera geometry, grouped predictive value, and fusion behavior remain for subsequent work packages. Chronos-2 and PatchTST were outside the registered CPU selection. The GPU and score-release gates retain their own prerequisites.
