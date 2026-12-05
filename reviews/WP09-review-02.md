# WP09 review 02 (fresh, independent reviewer, 2026-11-27)

Scope: wp09/{paths,extract,prefetch,train,jobs,freeze,score,recompute,pack_data}.py, slurm/{env.sh,run_all.sh,submit_wp09.sh,wp09.sbatch,cpu.sbatch,collect_wp09.sh,status.sh}, scripts/pack_for_ruche.ps1, requirements-ruche.txt, configs/encoders.json, configs/wp09.json, tests/unit/test_wp09.py, tests/unit/test_wp09_paths.py, plus the rebound extractors (wp02/data.py cache_dataset, wp06/multimodal_features.py main, wp07_repair/features.py main, wp04/encoders.py snapshot/load_encoder, wp04/run.py RAW) and the batch path (wp05/batch.py pack, wp05/replay.py, wp05/fusion.py, wp04/adapters.py). Single seed [0] is user-authorized and is not treated as a defect.

## Verdict: PASS WITH FINDINGS

No critical finding. I found no path from outer-test labels into training, calibration or selection, and the batch memoization is content-safe. The encoder rebinding covers every module-level copy the extractors use. Three major findings need fixing **before the code archive is re-packed and uploaded**:
- the independent recomputation can never pass with one seed (finding 1);
- the laptop cannot verify the freeze after download (finding 2);
- rerunning `run_all.sh` over an existing tree makes every existing fit fail, and blocks the results archive (finding 3).

## Commands run (workspace root, one Python process at a time)

| Command | Exit | Result |
|---|---|---|
| `python -B -m unittest discover -s tests/unit -v` | 1 | 29 tests. One error, `test_wp09_paths.Rebinding.test_training_rebinding` (descriptor cache absent). This is expected locally |
| `python -B -m unittest discover -s tests` | 0 | 41 tests OK |
| Audit-hook trace (scratchpad `trace_opens.py`): both suites, then imports of wp09.{extract,jobs,score,freeze,recompute,prefetch}, wp07_repair.{inputs,warning}, wp06.multimodal_features, wp04.run; records every workspace file opened | 0 | Every file opened lies inside the `pack_for_ruche.ps1` items (release files, artifacts/wp05/F1*.pt, configs/{encoders,real-*,wp02..wp06,wp09}.json, status/WP05.json). Nothing outside |
| `python -B -c "import wp07_repair.features, wp05.quality, wp09.extract"` | 0 | Extraction-path imports resolve (transformers is imported; no encoder is loaded) |
| `grep` of every `^from/import wp*` | — | Only packed packages (wp01–wp07, wp07_repair, wp09) are imported |
| `bash -n` on all 7 slurm scripts; `file`/`od -c` | 0 | Syntax OK. Shell scripts are LF. Some .py and .json files are CRLF or have a BOM, which is harmless for Python and JSON and hashes identically on both sides |
| `tar -tzvf D:/Project14/transfer/p14-code.tar.gz`, member sizes compared with the workspace | 0 | 163 entries, forward-slash names, no freeze file. **`wp09/pack_data.py` changed after packing (2077 → 2195 bytes)**: see finding 2 |
| Synthetic recompute (scratchpad `recompute_single_seed.py`): complete, internally consistent single-seed fits and score file in a temp root; `Release` faked, so no label was read | 1 | `"agree": false`, `completeness_problems` = every tool/arm "1 seeds", `max_relative_difference` 0.0: see finding 1 |
| Release inputs/folds only (no targets): events per tool | 0 | MATWI up to 360 events/tool (Set06); test tools per fold 4/4/3/3/3. Used for the memory estimate in finding 4 |

I did not run wp09.extract, wp09.prefetch, any encoder, any real fit, `wp09.freeze`, or `wp09.score --scope test`. I created no unlock file. Temporary files went only to the scratchpad and the system temp folder.

## Checks that passed

- **Encoder rebinding** (`paths.use_all_tool_caches(extraction=True)`). Every module-level copy that the extraction stages dereference is rebound in the stage subprocess before `main()` runs:
  - `mf.{OUT,canonical,CACHE,RAW}` and `rf.{MM,canonical,OUT,snapshot,RAW}`;
  - `enc.snapshot`. `wp04.encoders.load_encoder` resolves `snapshot` through its module global, so imported copies of `load_encoder` also use `hub_snapshot`.

  The copies left unbound (`wp06/train_real_force.CACHE`, `wp07_repair/warning.{MM,OUT}`, `wp04.run.RAW` users other than mf/rf) are not on the extraction or training path. On the training path, `tmh.{OUT,canonical}`, `ri.{MM,OUT}` and `rd/mf.CACHE` are rebound, and `events_for` derives ROOT from `OUT.parents[1]`, which is preserved.
- **Offline loading.** load_encoder needs only config.json + model.safetensors (DINO preprocessing is manual in `image_transform`; no preprocessor config is needed). AutoTokenizer needs tokenizer.json, tokenizer_config.json, vocab.json and merges.txt; all are listed. Mantis is built from config.json + safetensors with no hub call. These are the same bytes and packages (transformers 5.20.2, mantis-tsfm 1.1.0) as the audited WP04 load. `hub_snapshot` checks every file's SHA-256 before use. `prefetch` refuses inside a SLURM job, clears `HF_HUB_OFFLINE` before importing huggingface_hub, and pins the commit.
- **Raw-data coverage.** `pack_data.referenced()` includes the Nonastreda MAT file, all inspection images of both datasets and all MATWI pass CSVs. These are exactly the paths opened by cache_dataset, mf.main (images) and rf.main (MAT, CSVs, images). The count 3,667 = 3,363 MATWI events + 303 Nonastreda inspections + 1 MAT file.
- **Batch memoization** (train.py:139-169). `pack()` reads `p.query, p.time, p.ancestry, p.interaction, p.op` and readings `(key, payload, capture)`. The key covers `units`, `p.event`, `p.time`, reading keys and `p.interaction`. The fields left out are determined by those:
  - query = `e.query` per packet key; delayed packets get a distinct `/delayed` key and query=False;
  - ancestry = the reading keys (single-parent reports);
  - op only feeds force readings, which are never delayed;
  - capture is fixed per reading key by `acquired`.

  `fb` and `events` are constant within one fit, and the caches are local to `fit_and_forecast`. Replay (and so RNG consumption) still runs on every call, and the condition embedding is recomputed per call. I found no in-place mutation of batch tensors or of the nested `x`/`mask` dicts (fit_scales, the fusion forward and the adapters all allocate new tensors).
- **Sealing, calibration and selection.** `load_outer` keeps targets of outer-training tools only. Fit-derived quantities (fallback reference, Conditions, scales, bias, map, life) use `fit` only. The refit writes no `y`, and collect re-checks this. Calibration and thresholds read only the four inner OOF files of the same configuration under the current freeze. Selection (score.py, recompute.py) uses inner OOF only.
- **Single-seed consistency.** wp09.json budget (30/120/30/150), `jobs.configs`, the plan, `score.expected` and the test assertion all use `P["seeds"]`. The exception is recompute (finding 1).
- **Chain.** extract → prepare `afterok` → array `afterok` → collect `afterany`. The array cannot start without a freeze made after extraction and the passing test suites. `--parsable` `;cluster` stripping, `--export=NONE` + `SLURM_SUBMIT_DIR`, argument parsing with `--`, env.sh sourced before `set -u`, and the squeue guard against duplicate chains are all correct. Locks, unique tmp names and immutable plans from review 01 are present.

## Findings

### 1. major: `wp09.recompute` always fails with one seed (wp09/recompute.py:88, docstring :4)
- `if len(by_tool.get(u, {})) != 3:` hard-codes three seeds. Under `seeds: [0]`, every (dataset, arm, tool) is recorded as a completeness problem, so `agree` is false and the exit code is 1.
- Reproduced with a synthetic, perfectly consistent single-seed result set: `max_relative_difference` 0.0, yet exit 1.
- Runbook step 7 says recompute "must exit 0". As written, the contract stage-J check can never pass. The team then either ignores a failing independent check or edits frozen code after the unlock (recompute.py is listed in the freeze).
- Fix:
  - Read the expected seed set from configs/wp09.json (plain `json`, to keep the module independent) and require `set(by_tool[u]) == set(seeds)`.
  - Also flag an architecture with no refit at all. Today a missing arm is simply absent from `per` and goes unreported.
  - Update the docstring. Do this before re-packing.

### 2. major: the laptop cannot verify the freeze after download (slurm/collect_wp09.sh:27-29, wp09/train.py:52-53, wp09/jobs.py:166, RUCHE_RUNBOOK.md §6–7)
- `configs/wp09-freeze.json` lists every file under `artifacts/wp09-multimodal/features` and `artifacts/wp09-mantis/features` in `artifact_sha256`. The results archive contains neither folder.
- On the laptop, `check_freeze()` calls `sha()` on missing files and raises `FileNotFoundError`. So runbook §6 `wp09.jobs status` ("expect 150/150 complete under the freeze") crashes. The §7 reviewer has no tool to "check the freeze" either.
- The code archive already in `D:/Project14/transfer` is stale: `wp09/pack_data.py` was edited after packing (2077 → 2195 bytes). A freeze made from that archive would therefore also report a code mismatch against the laptop tree.
- Scenario: someone "fixes" the crash by re-freezing locally. That changes the freeze sha, so the unlock and every result's `freeze_sha256` disagree, and scoring is blocked or muddled.
- Fix:
  - Add `artifacts/wp09-multimodal/features artifacts/wp09-mantis/features` to the collect tarball (tens of MB).
  - Re-pack the code archive as the very last step after all edits. Optionally record per-member SHA-256 in a manifest, so the laptop tree can be compared with what ran.
  - Optionally add a `wp09.jobs status --results-only` mode that verifies `freeze_sha256` without re-hashing inputs.

### 3. major: rerunning `run_all.sh` over an existing tree turns every existing fit into a failure and blocks collection (slurm/run_all.sh:34, wp09/freeze.py:270, wp09/train.py:412-416, wp09/jobs.py:37-42, slurm/collect_wp09.sh:17-22)
- `run_all.sh` deletes the freeze, and the new freeze embeds `frozen=<timestamp>`. Its sha therefore always differs, even with identical code and caches.
- Every existing result then counts as not finished (`jobs.finished`), is re-launched, and `run_task` raises `exists from another freeze; move it away`. Each such fit is reported `FAILED`, and its refit is blocked.
- The collect job then flags every old-freeze file as an integrity problem and exits 1, so no `wp09-results.tar.gz` is produced, not even for the new fits.
- The runbook triggers this itself. Its "Frozen files changed" row says to re-pack and rerun `run_all.sh`, and step 3 unpacks over the same `p14` folder, so `artifacts/wp09/fits` survives. The whole array is wasted.
- Fix (any of these):
  - In `run_all.sh`, move `artifacts/wp09/fits` and `artifacts/wp09/jobs` to `artifacts/wp09/superseded-<date>/` before submitting (or refuse with a clear message).
  - Make the freeze identity content-based (exclude the timestamp from the hashed payload, or compare `code_sha256` + `artifact_sha256`).
  - Have collect archive stale results separately instead of failing.

### 4. minor: memoization keeps batches that are never reused (wp09/train.py:307, :163)
- `forecast()` uses `keep=True`, but each (unit, view) forecast is packed exactly once. A refit therefore retains all 88 views × 3–4 test tools. At about 30 KB per event per tool, with up to 360 events (Set06), that is about 2–3 GB that is never hit.
- The training LRU (64 entries of 2-tool batches, ≤ about 1.4 GB) has a near-zero hit rate, because the tool pairs are reshuffled every epoch and the outage views change.
- This is safe within 32 GB for one-configuration elements. With multi-configuration plans (several refits at once), it could approach the 4 GB/CPU limit.
- Fix: use `keep=False` in `forecast`, and shrink the LRU (for example 8) or bypass it for training batches. The bit-identical outputs are unaffected.

### 5. minor: idle CPU allocations (slurm/run_all.sh:39-40, wp09/extract.py:144, slurm/env.sh:27-29; wp09/jobs.py:105-138)
- The extract job requests 4 CPUs and 32 GB but uses 2 threads: the stage sets `torch.set_num_threads(2)` and `OMP_NUM_THREADS=2`. Half the allocation idles for up to 4 h.
- In each training element, the refit runs alone on 2 of 8 CPUs after the inner fits, so about 75% of the CPUs idle for roughly a quarter of the element's walltime.
- Fix: request `--cpus-per-task=2 --mem=16G` for extract (or raise its threads). Accept the refit tail, or stagger two configurations per element.

### 6. minor: a requeued element finds its own locks and fails every fit (wp09/train.py:385-406, slurm/wp09.sbatch)
- Locks are stale only after 6 h, and they record host and pid but not the Slurm job.
- If Slurm requeues an element after a node failure, the new run sees the dead run's locks, raises "lock held" for each fit, and blocks the refit. Recovery needs a manual `submit_wp09.sh`.
- Fix: write `SLURM_JOB_ID`/`SLURM_ARRAY_TASK_ID` into the lock and treat a lock from the same array task, or from a job no longer in `squeue`, as stale. Or add `#SBATCH --no-requeue`.

### 7. minor: environment robustness (slurm/env.sh:17-18, wp09/paths.py:40-41, wp09/prefetch.py:25)
- An empty `$WORKDIR` (for example if a `--export=NONE` job does not get the profile variable) silently gives `P14_DATA=/p14_data` and `HF_HOME=/hf_cache`.
- `hub_snapshot` builds `$HF_HOME/hub` itself, while `hf_hub_download` honours `HF_HUB_CACHE`/`HUGGINGFACE_HUB_CACHE` if a site profile sets them. A download would then land somewhere `hub_snapshot` never looks; it fails loudly, but confusingly.
- Fix:
  - Add `: "${WORKDIR:?WORKDIR unset}"` in env.sh.
  - `export HF_HUB_CACHE="$HF_HOME/hub"`.
  - Pass `cache_dir=Path(os.environ["HF_HOME"])/"hub"` to `hf_hub_download`.

### 8. minor: resubmission over-allocates and trusts a failing squeue (slurm/submit_wp09.sh:12, :22-27)
- The script re-plans all 30 configurations, so already-complete elements still queue for 8 CPUs only to skip their work. The runbook says it "resubmits only what is missing".
- `squeue ... || true` inside `$(...)` treats a failing `squeue` (controller timeout) as "no jobs", and the script then deletes every lock.
- Fix: plan only configurations with a missing or stale role. Abort when `squeue` exits nonzero.

### 9. minor: the full chain is gated on bit-exact tests that have only run on Windows (slurm/run_all.sh:43; e.g. tests/test_wp03.py:298 and tests/test_wp04.py:138 use `rtol=0, atol=0`)
- If a Linux torch or BLAS build differs in the last bit, `p14-prepare` fails after the 1–4 h extraction. The array and collect then sit in `DependencyNeverSatisfied` until someone notices.
- Fix: run both suites once on the login node right after `pip install` (about 5 s, step 3 of the runbook), so environment issues surface before submission.

### 10. minor: documentation drift
- PIPELINE.md §3.6 says "the natural view and 88 outage views". `suites(large=True)` yields 88 views in total, including `physical/natural` (44 per policy).
- The recompute docstring says "x 3 seeds".
- status/WP08.json still states "450 fits".
