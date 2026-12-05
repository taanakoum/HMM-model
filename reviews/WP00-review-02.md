# WP00 independent boundary review 02

2026-11-19. Reviewer `wp00_final_review`. **PASS for the WP00 audit boundary.** Recommendation to advance to WP01. Review scopes were `fit_scope=[]`, `support_scope=[]`, `query_scope=[]`. Outer scores stayed locked.

| Severity | Finding and disposition |
|---|---|
| Major from review 01, resolved | Independently enumerated checkpoint filenames at all five specified roots and recomputed SHA-256 for all 435 files. Every path and digest matched the corrected inventory and each decision was reject. The pdmfm runs root contains 333 candidates, rulfuse runs contains 101, and D:/Project14/weights contains one. D:/RULModel/runs contained zero. The sibling OmniFuser runs directory was absent. The inventory covers extension-matched candidates, including fixtures. No checkpoint was deserialized. |
| Minor from review 01, resolved | The CPU plan now identifies its local external inputs. The audit identifies force magnitude as the fourth channel of the legacy cache. |

All 18 workspace hashes in the package ledger matched. The 1,085 manifest entries comprise 51 pinned Git blobs, two acquisition manifests, 535 raw inputs, 48 legacy feature-store files, 14 frozen snapshot files and 435 quarantined checkpoints. The referenced 224×672 legacy DINO-B tool transform is present in the source cache metadata. I inspected the audit and preflight scripts, test assertions, governance records and quality schema. The registry specifies separate strict and exposed paths and zero fits. The plan keeps CPU and GPU admission gates separate.

| Artifact | Reviewed SHA-256 |
|---|---|
| Project14_Implementation_Prompt.md | 4f4a9bfa4c1a16c2d745abcd4fb1f640959f8a5954afbd87cd72d0721efd7a05 |
| REUSE_MANIFEST.json | c26ff939c3f5e14ef5a5020bd77504b06956ce078d96f91157827ede3dec3f94 |
| scripts/audit_wp00.py | aa5a86692a2ac544bad2029fc1aac05f3a58ae6055eca547f9391b5490f9288b |
| configs/baseline.yaml | a1701e58c55642923970dc9359314fcd5af62407d8c1ed8a9b49edf7faa01b5f |
| configs/quality.yaml | 70e74a7df2077bc7e71151d5c1d1f810c62de26145c7093c553d1f5f8c7a7fe4 |
| reviews/WP00-review-01.md | 498f68631d260a4e7311bc872ec5ac4ec010bda663c0994b9c25445db58e15b7 |

The following commands ran from the HMM model workspace with exit code 0.

~~~powershell
& 'D:\Project14\.venv\Scripts\python.exe' -B -m unittest discover -s tests -v
& 'D:\Project14\.venv\Scripts\python.exe' -B scripts/wp00_preflight.py
~~~

Seven tests passed in 4.553 seconds. The real preflight confirmed 512 label rows and 512 tool photos for Nonastreda, and 1,803 MATWI metadata rows across 17 sets with 103 image-only and 122 sensor-only rows. The inspected 256-sample prefix had strictly increasing timestamps. The float64 CPU gradient was 6.0. The bounded probe recorded 0.046875 process CPU seconds, 0.111 elapsed seconds and zero GPU seconds.

Independent PowerShell verification used `Get-ChildItem -LiteralPath $root -File -Recurse -Force` with an extension filter for each existing root, followed by `Get-FileHash -Algorithm SHA256 -LiteralPath $f.FullName` for every matched path. The comparison against the manifest rejected mismatched path, digest, count or decision. The same hash command checked each path in the ledger's artifact map. Both comparisons exited 0.

Raw checksums inherited from acquisition manifests, full-record timing, duplicate content, physical identity, endpoint verification and executable split manifests remain WP01 work. Checkpoint loading and encoder geometry acceptance remain WP04 work. The observed scope isolation is an audit and configuration finding. Executable training and scoring isolation needs its later fit-spy tests. GPU allocation remains zero.
