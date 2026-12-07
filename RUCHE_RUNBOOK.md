# Project 14 on Ruche: runbook (Nonastreda first, all three modalities, GPU)

This runbook takes you from the laptop to results you can open freely. It uses its own setup on Ruche: its own `p14` conda environment, a git clone of the repository, our own Nonastreda upload and our own weights cache (nothing from RUL-Fuse is required).

- **Part A** sets up once (about 30–40 minutes).
- **Part B** runs everything by hand with one command.
- **Part C** covers watching, recovering, downloading and troubleshooting.
- **Part D** runs the Claude Code RCA loop, which replaces Part B: Claude stages, monitors and analyses the runs itself.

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
laptop: tests → push to GitHub; upload the data (0.3 GB)
Ruche once: connect → create the p14 env → git clone the code → unpack the data → download encoders
Ruche run:  bash slurm/run_all.sh gpu          (by hand, Part B)   or   claude → /rca-bootstrap   (Part D)
   extract (cpu_med) ─┬→ prepare (cpu_short: freeze + tests) ─┬→ train (gpua100 array, 4 GPUs) → collect (cpu_short)
   gpucheck (gpu_test)┘                                        │
laptop: download results → status → score (inner, test, studies, adaptation) → recompute
```

### Lessons from RUL-Fuse, OmniFuser and earlier Project 14 work, and where they are applied

| Lesson | Applied in |
|---|---|
| `conda init` / `conda activate` edit `~/.bashrc`, which Ruche forbids | `slurm/env.sh`: `module load` + `source activate` |
| `--export=NONE` jobs start without the `module` command | `env.sh` sources `/etc/profile` |
| A PyTorch environment can fill the 50 GB home quota | §4: check the quota; optionally link `~/.conda` into `$WORKDIR` |
| pip's default torch has no V100 kernels; the `cu126` build runs on V100 and A100 | §5: torch is installed from the `cu126` index |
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

The data archive (already built: `D:\Project14\transfer\p14-data.tar.gz`; rebuild only if it is missing):

```powershell
& $py -B -m wp09.pack_data      # -> D:\Project14\transfer\p14-data.tar.gz, 304 files, about 0.3 GB
```

The code goes to Ruche through GitHub (§6), because the RCA loop (Part D) needs a git clone. Commit and push first:

```powershell
git status                      # must be clean, or commit first
git push origin main
```

`p14-code.tar.gz` remains a fallback for running Part B without git.

## 3. Connect

```powershell
$RucheLogin = "your-ruche-login"
$Ruche = "$RucheLogin@ruche.mesocentre.universite-paris-saclay.fr"
ssh $Ruche
```

Define both variables in every new PowerShell window: `scp` reuses them.

## 4. Storage

| Path | Holds |
|---|---|
| `/workdir/<login>/p14` | This project's code (a git clone); logs in `artifacts/wp09/logs/` |
| `/workdir/<login>/p14_data/raw/nonastreda` | Our raw Nonastreda upload (§6) |
| `/workdir/<login>/hf_cache` | Weights cache: Mantis-8M, DINOv2-small, Qwen3-Embedding-0.6B (about 1.3 GB) |
| `/workdir/<login>/p14-rca/runs` | The RCA loop's run snapshots and results (Part D) |
| `~/.conda/envs/p14` | The `p14` environment (about 7–8 GB) |

The environment lives in your home folder unless `~/.conda` is a link into `$WORKDIR`. Check the quota:

```bash
ls -ld "$HOME/.conda"           # a folder: the env is in $HOME; ".conda -> /workdir/<login>/.conda": it is in $WORKDIR
ruche-quota 2>/dev/null || quota -s   # your own quotas (df shows the whole shared GPFS, not your quota)
```

If the home folder is close to its 50 GB limit, move the environments to `$WORKDIR` once (no conda job may be running):

```bash
mv "$HOME/.conda" "$WORKDIR/.conda" && ln -s "$WORKDIR/.conda" "$HOME/.conda"
```

## 5. Python environment: `p14`

You have already run `conda create -n p14 python=3.11 -y`. The remaining steps install torch from the CUDA 12.6 index, then this project's pins. **pip must run inside the code folder** (it reads `requirements-ruche.txt` from there), so §6 comes first if `$WORKDIR/p14` does not exist yet.

```bash
module load anaconda3/2023.09-0/none-none     # check the name with: module avail anaconda miniconda
source activate p14                            # never conda init/activate (they edit ~/.bashrc)
python -m pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126   # skip if already done
cd "$WORKDIR/p14"                              # the git clone from §6; ls requirements-ruche.txt must find it
python -m pip install --no-cache-dir -r requirements-ruche.txt
python -c "import torch, transformers, mantis, scipy, pandas; print(torch.__version__, torch.version.cuda, transformers.__version__)"
```

- The last line must print `2.14.1+cu126 12.6 5.20.2`. On the login node `torch.cuda.is_available()` may be `False`: that is normal there.
- If pip tries to replace torch, stop. Run `python -m pip install --no-cache-dir --no-deps -r requirements-ruche.txt` instead, then repeat the check.

| Message | Meaning and fix |
|---|---|
| `ERROR: Could not open requirements file: ... 'requirements-ruche.txt'` | pip ran outside the code folder (for example in `~`). `cd "$WORKDIR/p14"` and repeat |
| `Error processing line 4 of .../_cuda_bindings_redirector.pth ... No module named '_cuda_bindings_redirector'` | A warning only: a leftover start-up file of the `cuda-bindings` package whose module is missing. Run `python -m pip show cuda-bindings`. If it is installed, reinstall it at the shown version: `python -m pip install --no-deps --force-reinstall cuda-bindings==<version>`. If it is not installed, the file is an orphan: `mkdir -p ~/p14-orphans && mv "$CONDA_PREFIX/lib/python3.11/site-packages/_cuda_bindings_redirector.pth" ~/p14-orphans/` |
| `PackagesNotFoundError` during `conda create` | add `-c conda-forge` |
| `Cannot uninstall <package> None ... no RECORD file`, or `No module named 'typing_extensions'` when importing torch | The env is half-installed (an interrupted or mixed install). Do not repair it package by package: `source deactivate; mv ~/.conda/envs/p14 ~/.conda/envs/p14-broken-$(date +%Y%m%d)`, then `export PYTHONNOUSERSITE=1`, create the env again and repeat this section. Delete the `-broken` copy once the check passes. Also check `ls ~/.local/lib/python3.11/site-packages`: packages installed there with `--user` leak into every env |

`slurm/env.sh` already names `CONDA_MODULE="anaconda3/2023.09-0/none-none"` and `CONDA_ENV="p14"`. Edit it with `nano slurm/env.sh` only if your module name differs (in Part D, Claude may not edit it: change it yourself and commit).

## 6. Code and data

**Code: a git clone.** The RCA loop commits, reverts and publishes, so it needs a real clone, not the unpacked archive. If you already unpacked `p14-code.tar.gz` into `$WORKDIR/p14`, move that folder aside first (nothing is deleted):

```bash
cd "$WORKDIR"
[ -d p14 ] && [ ! -d p14/.git ] && mv p14 "p14-tar-$(date +%Y%m%d)"
git clone https://github.com/taanakoum/HMM-model.git p14      # full clone, not shallow
cd p14 && git log --oneline | head -3                         # the latest commit must match the laptop's (git log on the laptop)
git config user.name "taanakoum"                              # the identity of your published commits
git config user.email "<the email of your GitHub account>"
```

Pushing from Ruche (the RCA loop publishes accepted changes to the `rca-loop` branch) needs GitHub credentials on Ruche. Choose one:

- **SSH key** (recommended): `ssh-keygen -t ed25519 -C ruche` (press Enter for the defaults), add `~/.ssh/id_ed25519.pub` to GitHub → Settings → SSH keys, then `git remote set-url origin git@github.com:taanakoum/HMM-model.git` and `ssh -T git@github.com`.
- **Token over HTTPS**: create a fine-grained personal access token with *Contents: read and write* on this repository only; git asks for it at the first push (`git config credential.helper store` keeps it in `~/.git-credentials`, readable only by you).

Check: `git ls-remote origin` lists `refs/heads/main`. A push is tested later by the loop's first publish.

**Data: our own upload.** Laptop:

```powershell
scp D:\Project14\transfer\p14-data.tar.gz D:\Project14\transfer\p14-data.tar.gz.sha256 "${Ruche}:/workdir/$RucheLogin/"
```

Ruche:

```bash
cd "$WORKDIR" && sha256sum -c p14-data.tar.gz.sha256     # must print: p14-data.tar.gz: OK
mkdir -p p14_data && tar -xzf p14-data.tar.gz -C p14_data
ls p14_data/raw/nonastreda                               # forces_xyz_raw.mat, tool/, labels.csv, ...
```

The extraction job checks every file it reads against the release's SHA-256 and stops on any mismatch. Check which copy the jobs will use (it must print `/workdir/<login>/p14_data`):

```bash
cd "$WORKDIR/p14" && source slurm/env.sh && echo "$P14_DATA"
```

## 7. Download the encoders (login node; the only internet step)

```bash
cd "$WORKDIR/p14" && source slurm/env.sh
python -B -m wp09.prefetch
```

- Expected: three lines `force|image|text: <repo>@<revision> verified (...)`, then `all encoders present and verified`.
- The pinned files are Mantis-8M (31 MB), DINOv2-small (85 MB) and Qwen3-Embedding-0.6B (1.2 GB).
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
| `QOSMaxGRESPerUser` in squeue | Your 4 GPUs are busy (for example with other jobs of yours) | Wait, or use CPU mode |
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

---

# Part D: Run the Claude Code RCA loop (instead of Part B)

The loop (`CLAUDE.md`, `README.md`) runs Claude Code **on a Ruche login node**, inside the git clone. Claude submits only through `tools/rca/stage.py` (never `run_all.sh`), monitors every job, reads the results and records everything in `RCA_LOG.md`. Prerequisites: §3–§7 done (env, clone, data, encoders). §8 is optional: the loop's prepare step runs the same tests.

## 16. Install Claude Code (once)

```bash
curl -fsSL https://claude.ai/install.sh | bash      # native installer into ~/.local; never into the p14 env
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bash_profile && source ~/.bash_profile
claude --version
```

The first `claude` start asks you to log in: open the printed link in the laptop's browser and paste the code back.

## 17. Start a loop session

Use `tmux`, so the loop survives a dropped SSH connection:

```bash
tmux new -s rca                                     # later: tmux attach -t rca  (detach: Ctrl-b then d)
cd "$WORKDIR/p14" && source slurm/env.sh            # the loop's tools need the p14 env and $P14_DATA
git pull --ff-only                                  # take changes pushed from the laptop
claude --model opus
```

In Claude Code, the first time:

```text
/rca-bootstrap
```

It checks the environment, creates the ledger (`.rca/`) and the code map, opens IT-000, and stages the **baseline full run** (the registered v6 protocol, 115 fits, about 2–6 GPU-hours, 1–2 h wall time plus queue). It then reads the results, calibrates the cheaper proxy run, and continues with `/rca-iterate`. It asks you before any change to an invariant (`rca.config.json`).

Later sessions: `tmux attach -t rca`, or start again as above and type `/rca-status`. To pause cleanly: `/rca-pause`.

## 18. Where to look

| What | Where |
|---|---|
| Every change, hypothesis, result and decision | `RCA_LOG.md` (rendered from `.rca/ledger.json`) |
| Runs and their results | `$WORKDIR/p14-rca/runs/<run>/` (`metrics.json`, logs, `diagnostics.md`) |
| Your jobs | `squeue -u $USER` (RCA jobs start with `rca-`) |
| Accepted changes | the `rca-loop` branch on GitHub (`publish_branch` in `rca.config.json`) |

| Problem | Fix |
|---|---|
| A hook refuses a command (`RCA GUARD: ...`) | Intended: the rules forbid it (raw `sbatch`, installs into `p14`, reading credentials, ...). Claude adapts; do not disable the hooks |
| `sbatch not found` from `stage.py` | Claude is not on a Ruche login node (for example on the laptop). Start it on Ruche |
| `git push` fails at the first publish | Credentials missing (§6): add an SSH key or a token, then tell Claude to retry the publish |
| `claude: command not found` in a new shell | `source ~/.bash_profile`, or check `~/.local/bin` is on `PATH` |

# Part E: Overnight run of the wear-label branch, then a continuous RCA loop

Branch `labels/nonastreda-wear-v1` carries IT-000 to IT-007:

| iteration | change |
|---|---|
| IT-000 | wear-threshold labels |
| IT-001 | inputs extended past the old "dulled" call |
| IT-002 | arm A1rw, a training-only wear target |
| IT-003 | inspection-informed setting |
| IT-004 | LoRA wear sensor |
| IT-005 | life-third report and the forward-only HMM test |
| IT-006 | maintenance-log text carrying chip and workpiece photo information |
| IT-007 | the wear sensor trained inside the A1rw fits (no manual job) |

Run it in its **own folder**, so it never touches the earlier run.

## 19. Before you start

1. Wait until the earlier run's jobs are gone: `squeue -u $USER` shows no `p14-*` jobs. Ruche allows 4
   GPUs per user, and `run_all.sh` refuses to start while `p14-*` jobs exist.
2. On the laptop, push the branch: `git push origin labels/nonastreda-wear-v1`.
3. On Ruche, on the login node:
   ```bash
   cd $WORKDIR
   git clone -b labels/nonastreda-wear-v1 git@github.com:taanakoum/HMM-model.git p14-wear
   cd p14-wear && source slurm/env.sh
   sha256sum labelsets/nonastreda-wear-v1/overlay/inputs.non-gap-v1.json \
             labelsets/nonastreda-wear-v1/overlay/targets.non-gap-v1.json \
             labelsets/nonastreda-wear-v1/wear.json
   # expect c8579ae4..., c22b510d..., 70dbccbe... (configs/wp09.json pins them; a fit refuses any other bytes)
   ```
   No new data upload is needed. The labels and the input overlay are in the repo, and the raw data in
   `$P14_DATA` is unchanged. The encoders are already in `$HF_HOME`.

## 20. Option A: one command, simplest overnight

```bash
tmux new -s wear                 # detach: Ctrl-b d ; reattach: tmux attach -t wear
cd $WORKDIR/p14-wear && source slurm/env.sh
bash slurm/run_all.sh gpu        # extract -> prepare (freeze + all tests) -> 4-GPU training array -> collect
bash slurm/status.sh             # progress
```

What runs, in order:

1. **Extraction** of all 1,024 events (CPU), including the maintenance-log text (IT-006), plus a fresh
   freeze that includes the label and input files.
2. **The unit tests.** The chain stops here if one fails.
3. **25 configurations × 5 fits** on 4 GPUs: A0, A1, A1r, A1rw and A2, over 5 folds. Each A1rw fit also
   trains its LoRA wear sensor (IT-007).
4. **Collect:** integrity checks, diagnostics, the inspection setting, the sensor-informed forecasts and
   the life-third report.

The next morning, look at:

| file | what it is |
|---|---|
| `artifacts/wp09/score/diagnostics.md` | run health |
| `artifacts/wp09/score/life_thirds_inner.md` | each arm vs elapsed time, early / mid / late |
| `artifacts/wp09/inspection/measured/summary_inner.json` | inspection-informed setting |
| `artifacts/wp09/inspection/sensor/summary_inner.json` and `artifacts/wp09/wear_sensor/<ds>/fold*/inner*.json` | sensor setting; `validation_errors` hold the per-tool bias (bar: about 10 µm) |
| inner selection | `python -B -m wp09.score --scope inner`, in a CPU job, as in §13 |

## 21. Option B: baseline through the RCA loop, then continuous improvement

Use this when the loop should own the baseline and keep improving the model afterwards.

```bash
tmux new -s rca-wear
cd $WORKDIR/p14-wear && source slurm/env.sh
claude --model opus
#   /rca-bootstrap   environment checks, code map, ledger (its own, in this folder), then the FULL baseline
#                    through tools/rca/stage.py (its harvest runs slurm/collect_wp09.sh: inspection setting +
#                    life-third report), monitored to completion, recorded, proxy calibrated, then /rca-iterate
#                    continues on its own
```

Nothing else to submit. The LoRA wear sensor trains **inside every A1rw fit** (IT-007), so the loop's
chain includes it automatically, and its full-run harvest (`collect_wp09.sh`) builds:
- the sensor-informed forecasts;
- the inspection-informed setting;
- the life-third report.

`slurm/wear_sensor.sbatch` remains only for a standalone rerun of the sensor.

How the loop behaves:
- **Budgets:** its limits are in `rca.config.json`, 12 GPU-h/day by default.
- **What it does:** each iteration is one change, a proxy run, an inner out-of-fold decision and a
  review. It never reads outer-test results outside a milestone.
- **Pause:** type `/rca-pause`, or press Ctrl-b d to detach and leave it running.
- **Status:** `/rca-status`, or `RCA_LOG.md` in the folder.

**What the loop should look at first.** The backlog is in DECISIONS.md, IT-000 to IT-007:
1. A1rw vs A1r, from inner selection and `life_thirds_inner.md`.
2. Whether the sensor clears the about 10 µm per-tool bar. If it does, feeding its estimate into the
   model is the next registered change.
3. The isotonic label variant as a sensitivity run: switch `release_overlay` targets to
   `overlay/targets.non-gap-v1.iso.json` and pin its SHA-256.
4. MATWI: a readings file in the same schema, plus a threshold.

## 22. If something fails

| symptom | fix |
|---|---|
| "Overlay ... differs from its pinned SHA-256" | The checkout altered bytes. `.gitattributes` marks `labelsets/**` binary; re-clone. |
| "Descriptor cache ... built from other inputs" | Stale caches. Re-extract (`run_all.sh` always does; `stage.py` does when extraction-sensitive files changed). |
| A unit test fails in prepare | Read `artifacts/wp09/logs/p14-prepare-*.out`. Do not skip tests. |
| The sensor fails on a transformers layout | A1rw fits record it as a warning (`wear_sensor.error` in the fit result) and still finish. `wp09/wear_sensor.py` `TARGETS` lists the accepted projection names. |
| Extraction stops at "a log contains a forbidden word" or "reports do not match" | A maintenance-log safety check fired (IT-006). Read the message. Never disable the check. |
