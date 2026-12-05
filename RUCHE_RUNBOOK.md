# Project 14 on Ruche: runbook (Nonastreda first, all three modalities, GPU)

This runbook takes you from the laptop to results you can open freely. It is built on the RUL-Fuse runbook (`RUL Model/docs/RUCHE_RUNBOOK.md`) and reuses what you already set up on Ruche for RUL-Fuse: the conda environment, the Nonastreda raw data and the weights cache.

- **Part A** sets up once (about 20 minutes if RUL-Fuse's setup is still there).
- **Part B** runs everything with one command.
- **Part C** covers watching, recovering, downloading and troubleshooting.

Blocks marked `bash` are typed **on Ruche** (SSH session). Blocks marked `powershell` are typed **on the laptop**, in the project folder. `PIPELINE.md` explains what each step computes.

---

## Overview

### What this run does

| | |
|---|---|
| Dataset | **Nonastreda only** (10 tools T1–T10). MATWI stays registered and is added later (§14) |
| Inputs | **All three modalities**: force (Mantis-8M tokens + 60 descriptors), tool photos (DINOv2-small), report text (Qwen3-Embedding-0.6B), plus measured quality |
| Fits | 20 configurations (A0, A1, A1r, A2 × 5 outer folds × seed 0) × 5 fits (4 inner + 1 refit) = **100 fits**, plus **15** learning-curve fits = **115 fits**. Every refit also stores the equal-weight **bag** of its 5 fits (no extra fit) |
| Results | **Not sealed**: test-tool labels are written into the outputs after training, and scoring needs no unlock |
| Device | **GPU** (`gpua100`, up to 4 A100s, 8 fits per GPU). A CPU mode is available (§11) |

### The path at a glance

```text
laptop: tests → pack code (3 MB) [→ pack data (0.3 GB) only if RUL-Fuse's copy is gone]
Ruche once: connect → clone the rulfuse env as p14 → unpack code → point at the data → download encoders
Ruche run:  bash slurm/run_all.sh gpu
   extract (cpu_med) ─┬→ prepare (cpu_short: freeze + tests) ─┬→ train (gpua100 array, 4 GPUs) → collect (cpu_short)
   gpucheck (gpu_test)┘                                        │
laptop: download results → status → score (inner, test, studies, adaptation) → recompute
```

### Lessons from RUL-Fuse, OmniFuser and earlier Project 14 work, and where they are applied

| Lesson | Applied in |
|---|---|
| `conda init` / `conda activate` edit `~/.bashrc`, which Ruche forbids | `slurm/env.sh`: `module load` + `source activate` |
| `--export=NONE` jobs start without the `module` command | `env.sh` sources `/etc/profile` |
| A PyTorch environment fills the 50 GB home quota | §4: `~/.conda` is a link into `$WORKDIR` (done for RUL-Fuse already) |
| pip's default torch has no V100 kernels; the `cu126` build runs on V100 and A100 | §5: the clone keeps RUL-Fuse's `torch 2.14.1+cu126` |
| A job whose log folder is missing dies without a log | `run_all.sh` and `submit_wp09.sh` create `artifacts/wp09/logs` |
| Compute nodes are offline; a missing checkpoint fails hours later | §7: encoders downloaded on the login node and checked against audited SHA-256 values; jobs run with `HF_HUB_OFFLINE=1`; `run_all.sh` refuses to submit without them |
| One small fit leaves a GPU mostly idle | 8 fits run side by side on each GPU (`slurm/wp09_gpu.sbatch`) |
| A GPU node can be broken ("CUDA-capable device busy") | Every GPU job tests CUDA first and exits with `BAD GPU NODE: <node>` |
| Results compared with each other must come from the same device | One run = one device; a refit refuses inner fits from another device; `collect` checks it |
| Thread pools larger than the granted cores slow everything down | `P14_THREADS` (1 per fit on GPU, 2 on CPU) |
| CRLF breaks bash; Explorer zips mangle names | `.gitattributes` LF; the packer refuses CRLF scripts; `tar` only |
| A resume must check the code, not only the settings | Every fit verifies `configs/wp09-freeze.json` (code, protocol, caches) |
| Interrupted work must resume, not restart | Finished fits are skipped; `submit_wp09.sh` submits only what is missing |
| Nothing on Ruche is backed up | §13 |

---

# Part A: Set up Ruche (once)

## 1. Concepts in one minute

- **Login node**: where you SSH in, install, download and submit. Never compute there.
- **Job**: a script plus resources, handed to SLURM with `sbatch`. It waits in a queue, then runs alone and writes a log.
- **Partition**: a group of nodes with its own limits. This run uses `cpu_short` (1 h), `cpu_med`, `gpu_test` (V100, 1 h) and `gpua100` (A100 40 GB, at most 4 GPUs in use per user).
- **Array job**: one script run as N numbered elements. Here, one element per GPU.
- **Dependency**: a job that waits for others (`afterok`: only if they succeeded).
- **`$WORKDIR`** (`/workdir/<login>`, 500 GB): everything goes here. **`$HOME`** (50 GB): configuration only.

## 2. Laptop: test and pack

```powershell
cd "C:\Users\ali_a\OneDrive\Desktop\HMM model"
$py = 'D:\Project14\.venv\Scripts\python.exe'
& $py -B -m unittest discover -s tests          # 41 tests, all OK
& $py -B -m unittest discover -s tests/unit     # 66 tests: one expected error (test_wp09_paths needs Ruche caches), 2 GPU skips
powershell -ExecutionPolicy Bypass -File scripts\pack_for_ruche.ps1   # -> D:\Project14\transfer\p14-code.tar.gz (+ .sha256)
```

Only if RUL-Fuse's Nonastreda copy is no longer on Ruche (§6):

```powershell
& $py -B -m wp09.pack_data      # -> D:\Project14\transfer\p14-data.tar.gz, 304 files, about 0.3 GB
```

## 3. Connect

```powershell
$RucheLogin = "your-ruche-login"
$Ruche = "$RucheLogin@ruche.mesocentre.universite-paris-saclay.fr"
ssh $Ruche
```

Define both variables in every new PowerShell window: `scp` reuses them. Your SSH key from RUL-Fuse still works.

## 4. Storage

| Path | Holds |
|---|---|
| `/workdir/<login>/p14` | This project's code; logs in `artifacts/wp09/logs/` |
| `/workdir/<login>/rul_data/raw/nonastreda` | RUL-Fuse's raw Nonastreda copy, **reused** (§6) |
| `/workdir/<login>/p14_data/raw/nonastreda` | Our own upload, only if the line above is missing |
| `/workdir/<login>/hf_cache` | Weights cache **shared with RUL-Fuse**; this project adds DINOv2-small and Qwen3-Embedding (about 1.3 GB) |
| `/workdir/<login>/.conda` | The `rulfuse` and `p14` environments |

Check that the conda link from RUL-Fuse is still there (it must show `.conda -> /workdir/<login>/.conda`):

```bash
ls -ld "$HOME/.conda"
```

If it is a normal folder instead, run the four lines of RUL-Fuse runbook §4 before §5.

## 5. Python environment: clone RUL-Fuse's

**Recommended: clone `rulfuse` into `p14`.** The clone has the CUDA 12.6 torch build (`2.14.1+cu126`, the same torch version this project pins) and transformers. Conda hard-links the files, so the clone takes a few minutes and little space. Installing this project's exact pins then touches `p14` only: RUL-Fuse keeps working.

```bash
module load anaconda3/2023.09-0/none-none     # the module RUL-Fuse uses (module avail anaconda miniconda)
conda env list                                 # must list rulfuse
conda create -n p14 --clone rulfuse -y
source activate p14
mkdir -p "$WORKDIR/p14" && cd "$WORKDIR/p14"   # unpack the code first (§6) if this folder is empty
python -m pip install --no-cache-dir -r requirements-ruche.txt
python -c "import torch, transformers, mantis, scipy, pandas; print(torch.__version__, torch.version.cuda, transformers.__version__)"
```

- The last line must print `2.14.1+cu126 12.6 5.20.2`.
- If pip tries to replace torch, stop. Run `python -m pip install --no-cache-dir --no-deps -r requirements-ruche.txt` instead, then repeat the check.

**If `rulfuse` no longer exists**, create `p14` fresh (15–20 minutes):

```bash
conda create -n p14 python=3.11 -y          # add -c conda-forge on PackagesNotFoundError
source activate p14
python -m pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-cache-dir -r requirements-ruche.txt
```

`slurm/env.sh` already names `CONDA_MODULE="anaconda3/2023.09-0/none-none"` and `CONDA_ENV="p14"`. Edit it with `nano slurm/env.sh` only if your module name differs.

## 6. Code and data

Upload and unpack the code (laptop, then Ruche):

```powershell
scp D:\Project14\transfer\p14-code.tar.gz D:\Project14\transfer\p14-code.tar.gz.sha256 "${Ruche}:/workdir/$RucheLogin/"
```

```bash
cd "$WORKDIR" && sha256sum -c p14-code.tar.gz.sha256     # must print: p14-code.tar.gz: OK
mkdir -p p14 && tar -xzf p14-code.tar.gz -C p14 && cd p14
ls "$WORKDIR/rul_data/raw/nonastreda"                    # RUL-Fuse's copy: forces_xyz_raw.mat, tool/, labels.csv, ...
```

- **If that `ls` lists `forces_xyz_raw.mat` and `tool`**, nothing more is needed. `slurm/env.sh` uses `$WORKDIR/rul_data` automatically when `$WORKDIR/p14_data` does not exist. The extraction job checks every file it reads against the release's SHA-256 and stops on any mismatch.
- **Otherwise**, upload our copy:

  ```powershell
  scp D:\Project14\transfer\p14-data.tar.gz D:\Project14\transfer\p14-data.tar.gz.sha256 "${Ruche}:/workdir/$RucheLogin/"
  ```

  ```bash
  cd "$WORKDIR" && sha256sum -c p14-data.tar.gz.sha256 && mkdir -p p14_data && tar -xzf p14-data.tar.gz -C p14_data
  ```

Check which copy the jobs will use:

```bash
cd "$WORKDIR/p14" && source slurm/env.sh && echo "$P14_DATA"
```

## 7. Download the encoders (login node; the only internet step)

```bash
cd "$WORKDIR/p14" && source slurm/env.sh
python -B -m wp09.prefetch
```

- Expected: three lines `force|image|text: <repo>@<revision> verified (...)`, then `all encoders present and verified`.
- The pinned files are Mantis-8M (31 MB; possibly already in the shared cache from RUL-Fuse, at another revision), DINOv2-small (85 MB) and Qwen3-Embedding-0.6B (1.2 GB).
- A checksum mismatch stops here: do not continue with different weights.

## 8. Check the code on Ruche (5 minutes, once per new code archive)

```bash
cd "$WORKDIR/p14" && mkdir -p artifacts/wp09/logs
sbatch --job-name=p14-precheck slurm/cpu.sbatch bash -c 'python -B -m unittest discover -s tests && python -B -m unittest discover -s tests/unit'
sbatch slurm/gpu_check.sbatch
squeue -u $USER
```

When both have finished:

```bash
tail -n 6 artifacts/wp09/logs/p14-precheck-*.out
tail -n 12 artifacts/wp09/logs/p14-gpucheck-*.out
```

| Log | Must show |
|---|---|
| precheck | `OK` for `tests` (41). `tests/unit` (111, 4 GPU tests skipped on CPU): only `test_wp09_paths` errors (it needs the caches built in §10) |
| gpucheck | `2.14.1+cu126 Tesla V100... matmul ok`, then `test_gpu_fit_is_reproducible ... ok`, `test_same_weights_give_the_same_forecast_on_cpu_and_gpu ... ok`, `test_a1r_gpu_fit_is_reproducible ... ok` and `test_a1r_fit_and_bag_run_on_gpu_and_match_cpu ... ok` |

Any other failure is a platform difference: stop and send the log.

---

# Part B: Run

## 9. Start of every session

```bash
ssh $Ruche
cd "$WORKDIR/p14" && source slurm/env.sh && mkdir -p artifacts/wp09/logs
bash slurm/status.sh
```

## 10. One command

```bash
bash slurm/run_all.sh gpu
```

It prints one job ID per step. If `p14-*` jobs are already queued it refuses to submit, and it never deletes old results: they are moved to `artifacts/wp09/fits-before-<time>`.

| Job | Partition, resources | Starts | Does | Estimated time |
|---|---|---|---|---|
| `p14-extract` | cpu_med, 2 CPUs, 32 GB, 2 h limit | At once | Label-free features for the 10 tools: descriptors, Mantis-8M + quality, DINOv2 tool photos, Qwen report text. Every raw file and encoder file is checked against its checksum | 15–30 min |
| `p14-gpucheck` | gpu_test, 1 V100, 30 min limit | At once, in parallel | §8's GPU checks | 3–5 min |
| `p14-prepare` | cpu_short | After extract | Freeze code, protocol and caches, then run all tests against the real caches | 5–10 min |
| `p14-wp09-gpu` array, **4 elements** | gpua100, 1 A100 + 8 CPUs each, 4 h limit | After prepare and gpucheck | The 115 fits packed onto 4 GPUs; 8 fits side by side per GPU; each refit starts as soon as its 4 inner fits finish and then builds the bag; A1, then A1r, are queued first | 30–60 min |
| `p14-wp09-collect` | cpu_short | When the array ends | Integrity checks (freeze, one device, no forecast tool among training-label tools, every refit has its bag, A1r used references), then `artifacts/wp09-results.tar.gz` | 2 min |

### Every queued run, ranked, with what it tells you

Fit times come from the laptop measurement on real Nonastreda data: 0.6 s per epoch at 2 threads, with patience-10 early stopping (contract ceilings 50/100/50/30 epochs). GPU times are an estimate: the laptop's small GPU was 2.1× slower than one CPU thread on this model, and an A100 on Linux has much lower launch overhead.

| Rank | Run | Fits | Time per fit (CPU / GPU est.) | What it answers |
|---:|---|---:|---|---|
| 1 | `p14-gpucheck` | – | 3–5 min total | Is the GPU path correct and reproducible on Ruche's hardware? |
| 2 | `p14-extract` + `p14-prepare` | – | 20–40 min total | Are all 3 modalities extracted from verified files, and does the frozen code pass every test on real caches? |
| 3 | **A1** × 5 folds (F1 cross-attention, degradation HMM) | 25 | 1–3 / 1–6 min | The main model: does it beat elapsed life and the constant predictor on unseen tools? |
| 4 | **A1r** × 5 folds (A1 + each tool's encoder embeddings measured against its own first run) | 25 | 1.2–3.6 / 1.2–7 min (+12–25% vs A1) | Do tool-to-tool offsets limit generalization? Read the paired `A1r − A1` |
| 5 | **A2** × 5 folds (A1 + 3 operating regimes) | 25 | 1–3 / 1–6 min | Does the factorial regime part help? |
| 6 | **A0** × 5 folds (simple gate fusion) | 25 | 1–3 / 1–6 min | Does cross-modal attention help, versus a gate? |
| 7 | **Learning curve** n = 2, 4, 7 training tools × 5 folds | 15 | 1–3 / 1–6 min | Is the model data-limited? (If error still falls at 7 tools, more tools help more than model changes) |
| – | **Bag** `<arch>+bag` (inside every refit: the 4 inner fits + refit, averaged) | 0 | +0.5–1 min per refit | Does averaging the fold's 5 fits reduce the error? Read the paired `<arch>+bag − <arch>`; the refit stays the primary result |
| – | Per-tool adaptation (inside every inner fit and refit) | 0 | +10–30 s per fit | How much of the error is a per-tool offset (target-exposed; not deployable) |

**Total:** about 90 × 1–3 min + 25 A1r × 1.2–3.6 min + 20 bags × 0.5–1 min ≈ 2.2–6.3 fit-hours, about 45% more than before A1r and the bag. Wall time is about 30–60 min of training on 4 GPUs, or about 15–25 min on CPU (§11). The whole chain takes about 55–100 min plus queue waiting; `gpua100` queues are usually the longest wait.

### What you can verify later without re-fitting on the GPU

Every fit saves everything needed to rebuild it: weights, PCA observation map and condition embedding (`.pt` next to each `.json`). So:

| Need | How, without a new fit | Reliable because |
|---|---|---|
| All metrics: MAE, coverage, calibration, warnings, outage-view MAE, bootstrap, controls, G2, adaptation summary | `wp09.score`, `wp09.fewshot score` on the laptop (seconds) | They only read saved forecasts |
| A new outage view, more quantiles, another diagnostic | `python -B -m wp09.reforecast <ds> <fold> <arch> 0 <role> --view <name>` on the laptop CPU | The same weights give the same forecast on CPU and GPU (gpucheck test, relative 1e-4). Rebuilt fits reproduce stored forecasts exactly (`test_saved_fit_rebuilds_and_reproduces_its_forecasts`) |
| Check that stored forecasts are what the weights produce | `wp09.reforecast ... --check` | Same |
| Check a stored bag | `python -B -m wp09.ensemble <ds> <fold> <arch> 0` rebuilds the 5 saved fits and recomputes the natural-view bag | The bag uses only saved weights |
| Confirm the GPU results with a CPU run | **Not needed and not meaningful**: training trajectories diverge slightly between devices (up to about 20% on a tiny synthetic fit), so a CPU refit would not match anyway. Correctness is shown by the gpucheck tests instead | – |
| A few fits failed or timed out | `bash slurm/submit_wp09.sh gpu`: only missing fits, on the GPU again | Never complete a GPU run with CPU fits: refits refuse mixed inner fits |
| More seeds, MATWI, A1c, the cross-material study | Need new fits (§14) | – |

## 11. CPU mode (alternative)

```bash
bash slurm/run_all.sh cpu
```

This runs one configuration per `cpu_med` element (4 fits × 2 threads), 24 elements (20 configurations + 4 study elements), 30 at a time. The work is the same and only the device differs. For this small model CPU is probably as fast as GPU, and CPU partitions usually start sooner. Use it if `gpua100` is congested. Pick one mode per run.

---

# Part C: Watch, recover, download

## 12. Watching and problems

```bash
squeue -u $USER          # PD waiting, R running, (Dependency) waits for an earlier step
bash slurm/status.sh     # fits done, failed fits, logs with errors
tail -f artifacts/wp09/logs/p14-wp09-gpu-<jobid>_0.out
ls artifacts/wp09/jobs/logs/      # one log per fit
grep -h WARNING artifacts/wp09/jobs/logs/*.log | sort | uniq -c | sort -rn | head   # runtime warnings so far
```

Each fit's log is a timestamped trace: start (device, fit/monitor/prediction tools), each phase's start, every 10th epoch (train loss, monitor score and best, gradient norm, clipped share), the early stop, the phase summary, a diagnostics line (training-tool vs prediction-tool MAE, modality presence, F1 interaction rate) and the total time. `WARNING` lines flag: a phase stopped by its ceiling (not converged), a monitor score that rose more than 20% after its best epoch, a vanishing gradient, a prediction-tool MAE more than twice the training-tool MAE, a nearly constant forecast, an HMM stuck in one state or moving backwards, a modality that never appears. A fit **stops** with the task, phase, epoch and tools in the message on: a non-finite loss, gradient or monitor score, a non-finite / non-positive forecast, crossed quantiles, or predictive weights that do not sum to 1.

| You see | Meaning | Do |
|---|---|---|
| A step ends and the later `p14-*` jobs disappear from `squeue` | extract, prepare or gpucheck failed; the dependent jobs are cancelled automatically (`--kill-on-invalid-dep=yes`) | `tail -n 40` that job's log; fix; `bash slurm/run_all.sh gpu` (if a job still shows `DependencyNeverSatisfied`, `scancel` it first) |
| `Raw Nonastreda data missing` | Neither data folder exists | §6 |
| `Artifact differs` or a hash error in extract | The raw copy differs from the release | Upload our copy (§6) |
| `BAD GPU NODE: ruche-gpuXX` | Broken GPU node | `bash slurm/submit_wp09.sh gpu -- --exclude=ruche-gpuXX` |
| An element `TIMEOUT` or `FAILED <task>` | A fit crashed or hit the limit | Read `artifacts/wp09/jobs/logs/<task>.log`. When no p14 job is left: `bash slurm/submit_wp09.sh gpu` (only missing fits; stale locks cleared) |
| `was trained on cpu; this refit runs on cuda` | Mixed devices | Resubmit in the original mode |
| `Frozen files changed` | Code changed on Ruche | Do not edit on Ruche. Re-pack on the laptop; `run_all.sh` starts clean |
| `QOSMaxGRESPerUser` in squeue | Your 4 GPUs are busy (for example with RUL-Fuse jobs) | Wait, or use CPU mode |
| `CUDA out of memory` | Unlikely (8 small fits use a few GB of 40) | `bash slurm/submit_wp09.sh gpu -- --cpus-per-task=4` (4 fits per GPU) |
| `Disk quota exceeded` | Home full | `ruche-quota`; check the `~/.conda` link; `rm -rf ~/.cache/pip` |
| Collect lists `bag failed` or `bag ... missing or incomplete` | The refit is saved; only its secondary bag failed or was interrupted | Run the command the message names, `python -B -m wp09.ensemble <ds> <fold> <arch> 0 --write` (CPU, a minute; no re-fit), then `sbatch slurm/cpu.sbatch bash slurm/collect_wp09.sh` |
| Collect exits with `INTEGRITY PROBLEMS` | A check failed; the archive is still written with the results as they are | Read the listed problems; fix; re-collect |

## 13. Bring the results home and look at them

```powershell
scp "${Ruche}:/workdir/$RucheLogin/p14/artifacts/wp09-results.tar.gz*" D:\Project14\transfer\
cd "C:\Users\ali_a\OneDrive\Desktop\HMM model"
tar -xzf D:\Project14\transfer\wp09-results.tar.gz -C .
& $py -B -m wp09.jobs status                         # expect 100/100 fits and 15/15 study fits
& $py -B -m wp09.diagnose                            # health report (also written by the collect job)
& $py -B -m wp09.score --scope inner                 # out-of-fold, architecture selection
& $py -B -m wp09.score --scope test                  # test tools (unsealed: no unlock needed)
& $py -B -m wp09.recompute                           # independent re-computation, must exit 0
& $py -B -m wp09.fewshot score --part studies        # learning curve: error vs number of training tools
& $py -B -m wp09.fewshot score --part adaptation     # per-tool adaptation (target-exposed diagnostic)
```

The reports are in `artifacts/wp09/score/` (`inner.json`, `test.json`, `recompute.json`, `studies.json`, `adaptation.json`, `diagnostics.md` / `.json`).

**Read `diagnostics.md` first**, before any score:

| Section | Look for |
|---|---|
| Warnings | Which kinds, and how many fits. A few ceiling warnings are normal; many in one phase mean that ceiling is too low |
| Convergence | `hit_ceiling` per phase; a large `inner_best_epoch_spread` means the refit's median epoch count is unreliable |
| Gradients | Median norm near 0 (vanishing) or growing (exploding); `clipped_share` near 1 is expected with norm-1 clipping |
| Overfitting | `generalization_ratio` = prediction-tool MAE / training-tool MAE. Near 1: no memorisation. Well above 2: the model memorises its training tools |
| Refit forecasts | Neural vs first-passage vs elapsed-life MAE; HMM `stage_time_corr` > 0 means the hidden stages advance with wear |
| Fusion | `fresh_*` modality presence, `interaction` (F1 cross-attention rate; near 0 on Nonastreda by design), gate weights, A1r reference coverage |
| Bag vs refit | Per test tool, whether averaging the 5 fits helped |
| Hardest test tools | The tools to inspect first in the per-fit logs |

Every fit's JSON also holds its training curves, monitor scores, per-module gradient norms and clipped fraction (`history`), so overfitting and vanishing gradients can be inspected directly. Nothing on Ruche is backed up: keep the archive.

## 14. Later: add MATWI

Set `"run_datasets": ["nonastreda", "matwi"]` in `configs/wp09.json` on the laptop, run `python -B -m wp09.pack_data` (about 11 GB), re-pack the code, upload both, and run `bash slurm/run_all.sh gpu` again. The extraction redoes all tools. A1c and the cross-material few-shot study then join automatically (35 configurations + 39 study fits).

## 15. Cluster rules

- Never compute on the login node. Installing, unpacking, `wp09.prefetch`, submitting and `status.sh` are fine.
- Use `cpu_short` and `gpu_test` only for jobs under 1 h, and request only what you use.
- Never edit `~/.bashrc` or run `conda init`.
- Help: <ruche.support@universite-paris-saclay.fr>, with your login, the job ID, the log and the command.
