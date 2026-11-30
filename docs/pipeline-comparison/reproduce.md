# Reproducing the comparison

On the experiment workstation, SuperMimic lives in `/home/roy/supermimic` and WBC in `/home/roy/wbc-mjlab`. Use SuperMimic's locked environment for its actor and the WBC environment for the common simulator. The commands below start from the SuperMimic checkout. Local logs and model weights require access to the matching experiment hosts or artifacts. The published score tables can be summarized separately.

```bash
SM=$PWD
WBC=$(realpath ../wbc-mjlab)
PY=/home/roy/miniconda3/envs/wbc-mjlab/bin/python
BASE=$WBC/logs/stability-final-v12/completed
ART=$SM/artifacts/pipeline-comparison
RUN=$SM/logs/pipeline-comparison
DOC=$SM/docs/pipeline-comparison
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$ART/py-extra"
```

## Source, datasets and weights

- Accepted SuperMimic weights are `a2r-lab/supermimic/model-vt2ualwi:v29`. The actor SHA-256 is `3ba1142cde277736e05d3aed308f92ca67682f1571ef8b5b35993155537ad690`. The native run used source `fc1aa9ed6b408f30713b0a7e9c4c2d85524293f2` plus the archived zero-action-noise patch. The patch SHA-256 is `0557de65353d9ec735d1d4eb0a399840d16448f148dda09fdb7d38c7f7550a1c`. [Native reproduction and artifact commands](../../REPRODUCTION_5090.md)
- The six corrected WBC runs use the archived v12 snapshot on A2R (`~/wbc-mjlab-revisions/stability-20261028-final-v12`). Its checksum manifest digest is `b327448336d595a857ee3603daecf5c2b9b3835270ccffdb5da88c111d17b722`. Original training jobs were G1 20236, Zest 19792, SE 19791, Zest-SE 19794, EE 19795 and EE-SE 19796. Each repeated native trial records the model digest. Fresh evaluation used jobs 20701–20706. [Per-checkpoint identities and paired trials](native-wbc.csv) · [Native repeat launcher](https://github.com/RX-00/wbc-mjlab/blob/dcf0c00/scripts/comparison/repeat_v12.sh)
- Matched SuperMimic used `95414486e85eda4c4290420760cf87380bd2af1a` with mjlab_research `dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd`, Torch 2.15.0 and MuJoCo/MuJoCo Warp 3.16.0. Seeds 42/43/44 ran sequentially on the local RTX 5090 under `supermimic-matched-20261120.service`. Each run's `status.json`, `gpu.csv`, `training.log`, checkpoint digests and CPU validation records are under `$RUN/supermimic-matched-20261120`. All training and validation services exited zero. Training took 14.246, 14.213 and 14.228 allocated GPU-hours, respectively. [Training queue](../../scripts/comparison/train_queue.py) · [Milestone validation](../../scripts/comparison/validate_queue.sh)
- Matched WBC used the checksummed archive of `ebc1b140bc3f21d1d2fe70f2a91b97aee2fe8e09`, the corrected 2.5 ms actuator configuration and the v12 Apptainer image. PPO jobs 20710 (wolf), 20711 (fox) and 20712/20755 (wolf) ran on RTX 5090s. The ten-iteration smoke job 20709 exited zero. The cluster directory `~/wbc-mjlab-runs/comparison-matched-20261120` holds console logs, saved weights and Slurm status files. Local validation units are `wbc-preview-validation-seed{42,43,44}.service`, with exports, remote checkpoint digests and parity evidence under `$RUN/wbc-matched/seed-*/iteration-*`. Checkpoints are exported from immutable PT files. [Training submission](https://github.com/RX-00/wbc-mjlab/blob/ebc1b14/scripts/comparison/submit_preview.sh) · [Validation launcher](https://github.com/RX-00/wbc-mjlab/blob/dcf0c00/scripts/comparison/validate_preview.sh)
- LAFAN uses the BFM-Zero full-length LFS object `f3a0c2810363f5c50bf4146fa2db33c1ff5b90d00cb7c0bc2aa4622696375e11`. Selection compares original take membership and validates source orientation and sampling. The 50 Hz BONES G1 conversion is shared by both trainers. The WBC conversion expands body-link poses and velocities through the nominal model. [External selection](../../scripts/comparison/select_lafan.py) · [BONES selection](../../scripts/comparison/select_motions.py) · [Partition packer](../../scripts/comparison/pack_partition.py)

## Evaluation and independent score reconstruction

The common simulator ran in the WBC environment with CPU MuJoCo and ONNX Runtime. SuperMimic's exported TorchScript actor uses one CPU thread. The common test example below produces all 240 existing-policy trials, including both tested horizons. Use a fresh output root or resume against matching immutable trial and trace hashes.

```bash
"$PY" "$WBC/scripts/comparison/sweep.py" "$BASE/Wbc-G1-20236" \
  "$DOC/lafan-motions.csv" "$ART/wbc-lafan" "$RUN/existing-test" \
  --actor "$ART/sm-300k" --actor "$BASE/Wbc-G1-20236" --actor "$BASE/Wbc-G1-Zest-19792" \
  --split test --rates 2 --horizons 15 45 --revisions none slow --workers 4
.venv/bin/python scripts/comparison/score.py "$RUN/existing-test" "$RUN/existing-test.csv" --split test
.venv/bin/python scripts/comparison/summarize.py "$RUN/existing-test.csv" "$DOC/overlap.csv" \
  "$RUN/existing-test-summary.json" --campaign existing --source lafan
```

To reproduce the table and paired interval from the published per-trial records, decompress `data/existing-test.csv.gz` into a temporary CSV, use that CSV in the summarizer above and select each actor's rate and horizon from `existing-selection.json`. Each compressed CSV contains the reference and trace SHA-256, duration, terminal state, complete scoring inputs reduced by trial, duration violations, latency and policy-output smoothness. The raw trajectory remains on the experiment host.

```bash
scores=$(mktemp)
gzip -dc "$DOC/data/existing-test.csv.gz" > "$scores"
.venv/bin/python scripts/comparison/paired_interval.py "$DOC/overlap.csv" --campaign existing --source lafan \
  --left "$scores" --left-task SuperMimic-GenCoord-G1 --left-planner 2 45 \
  --right "$scores" --right-task Wbc-G1-Zest --right-planner 2 45
```

Regenerate synchronized examples from the same states by using the BONES manifest and references in the sweep, the accepted actor and WBC Zest, 2 Hz and 45 preview steps. Score the resulting trace directory and pass those records to the deterministic example selector.

```bash
.venv/bin/python scripts/comparison/select_videos.py "$RUN/existing-bones-illustrations.csv" \
  "$RUN/existing-bones-illustrations" "$WBC/scripts/comparison/overlay.py" "$PY" \
  "$BASE/Wbc-G1-20236/evaluation/model.mjb.gz" "$DOC/videos"
```

The `matched-g1-comparison-results.service` user unit completed at 01:09 EST on November 27 with status 0. It scored each complete validation curve, selected checkpoints by the frozen BONES rule, and tested both sets of matched weights on both sources using the validation-selected and fixed planner schedules. The 48 selected-test directories under `$RUN/matched-selected-test` contain 5,760 raw traces before screening. Another 240 traces under `$RUN/existing-test` support the existing-controller comparison. [Results queue](../../scripts/comparison/finish_matched.py) · [Training records and exit status](data/training-records.json) · [Closed-loop controls](https://github.com/RX-00/wbc-mjlab/blob/a5fde13/scripts/comparison/controls.py)

From a clone with the published data and a SuperMimic Python environment, reconstruct the matched tables, rerun checkpoint and planner selection checks, validate the two duration diagnostics and redraw the figure. The report verifier rebuilds the results directly from per-trial records. The intervals use a fixed bootstrap random seed.

```bash
.venv/bin/python scripts/comparison/matched_report.py "$DOC"
.venv/bin/python scripts/comparison/verify_report.py "$DOC"
.venv/bin/python scripts/comparison/learning_curves.py "$DOC"
```

On the experiment host, rebuild the published matched tables from the local scoring outputs and validation diagnostics from their archived inputs.

```bash
.venv/bin/python scripts/comparison/progress_tables.py "$RUN" "$DOC"
.venv/bin/python scripts/comparison/validation_diagnostics.py "$RUN" "$DOC"
```

A 200-iteration seed-44 timing run on the workstation used the checksummed cluster source, training split and image. The persistent service `wbc-preview-local44-timing.service` owned the GPU process after launcher exit and finished with status 0. Its console, ownership and failure status are under `$RUN/wbc-local-44/console`. Iterations 50–150 averaged 1.189 s locally versus 1.084 s on wolf in the same iteration range for seed 42. Wolf's observed full-run pace and the remaining queue delay favored leaving the production seed on wolf. [Timing and process evidence](data/local-throughput.json)

## WBC recovery and the supplemental SuperMimic run

WBC training jobs 20710 and 20711 finished with exit code 0 in 62 h 53 min and 64 h 06 min. Job 20712 reported SIGSEGV after logging iteration 101,364. Its last immutable checkpoint was iteration 100,000. The Python stack was in the simulation step diagnostics when the fault surfaced. The underlying cause is unresolved.

Job 20755 on wolf resumed from checkpoint SHA-256 `9233106652667b1ecff905d3f57a5a35925fe5789214549eb3e40bfe1140c6ec` in the original image and source snapshot. The native loader restored model, optimizer and saved RSI statistics. The new process initializes fresh simulation episodes. A separate input copy advances the stored loop cursor to 100,001 because the checkpoint is saved after update 100,000. The validator retains the original allocation's 113,954 seconds in later GPU-hour totals, including work lost since the last save. The successor job completed its remaining 31 h 14 min with exit 0. Its final checkpoint SHA-256 is `cb14ccb0fc4c07701f30fd259ffe76560dd6f03f1452889815a6fc7721c3b1b0`. Total charged time for seed 44 was 62 h 53 min. The parent and child records are in the cluster campaign's `status/` directory. The console files are `console/preview-train-44-20712.log` and `console/preview-resume-44-20755.log` under that campaign. [Recovery launcher](https://github.com/RX-00/wbc-mjlab/blob/0efdae9/scripts/comparison/resume_preview.py)

The supplemental duration experiment started fresh with SuperMimic seed 42 from source `4824500fe3bcbc8e8fdc5412a8ced471b0083141`. The training source under `src/` was identical to the original matched run. Relative to the original seed-42 command, only the run name and maximum iterations differ. It uses the same packed training data, simulator source, ten-frame sensor history and learning-rate decay to 3% at 250k. The 300k checkpoint in this same fresh run provides the comparison for later checkpoints at 400k, 500k, 650k, 800k and 1M. BONES validation averages the fixed 5 Hz schedules with 0.30 and 0.90 s preview. The secondary external validation uses 2 Hz and 0.90 s. This is a single-seed duration diagnostic, separate from the original three-seed selection.

The training unit `supermimic-matched-1m-20261125.service` finished November 27 at 16:45 EST with exit 0 after 47.27 allocated GPU-hours. GPU process 2309548 belonged to its service cgroup after launcher exit. Its ownership, GPU sampling, training log and final status live in `$RUN/supermimic-matched-1m-20261125/seed-42/{ownership.json,gpu.csv,training.log,status.json}`. The companion `-validation.service` and `-scoring.service` units completed at 16:48 and 16:49 EST, both with exit 0. The final actor digest is `9d8ca1978f6348ad44c7908c33c6c9540efd03e855b7c69db6be0e742f4bc7e4`. [Duration scoring](../../scripts/comparison/duration_curve.py) · [Final curve](data/duration-curve.json) · [Commands, cgroups and status](data/training-records.json)

To repeat the single-seed training with the archived recipe, choose a fresh output directory and unit name. The queue records GPU PIDs and service ownership. The original 300k training used the same launcher with seeds 42, 43 and 44 and `--iterations 300000`.

```bash
unit="supermimic-1m-repeat-$(date +%s)"
systemd-run --user --remain-after-exit --unit="$unit" --working-directory="$SM" \
  "$SM/.venv/bin/python" -u "$SM/scripts/comparison/train_queue.py" \
  "$RUN/supermimic-matched-20261120/accepted-command.sh" "$ART/packed-train" "$RUN/$unit" \
  --iterations 1000000 --service "$unit.service" --seeds 42
systemctl --user status "$unit.service" --no-pager
```

The WBC seed-44 follow-up used four saved checkpoints between the last two original milestones. Its validation-only unit `wbc-preview-tail-seed44.service` exited 0. Inspect its journal with `journalctl --user -u wbc-preview-tail-seed44.service`. Each checkpoint's native parity record, SHA-256, rollout traces and completion marker live under `$RUN/wbc-matched/seed-44/iteration-*/`. The evaluator reads the 20712→20755 recovery record to find the correct immutable weights. [Validation launcher](https://github.com/RX-00/wbc-mjlab/blob/749e25e/scripts/comparison/validate_preview.sh)

```bash
WBC_PYTHON="$PY" "$WBC/scripts/comparison/validate_preview.sh" \
  "$SM" 44 20712 rxing@a2r-lab-server.dartmouth.edu 2219 180000 185000 190000 195000
```

To regenerate either video of the validation-selected weights, set `motion` to `run_stop_180_R_001__A329` or `turn_jump_360_R_002__A237`. Each panel receives the original terminal-state trace, initial state, revision and reference timestamps. The renderer checks the paired traces before drawing.

```bash
motion=run_stop_180_R_001__A329
traces=$RUN/matched-selected-test
MUJOCO_GL=egl "$PY" "$WBC/scripts/comparison/overlay.py" \
  "$BASE/Wbc-G1-20236/evaluation/model.mjb.gz" "/tmp/$motion.mp4" \
  --trial "$traces/sm-seed-42-iteration-150000-bones-2hz-45steps/SuperMimic-GenCoord-G1/2hz-45steps-none/$motion" \
  --trial "$traces/wbc-seed-42-iteration-175000-bones-2hz-45steps/Wbc-G1-Preview/2hz-45steps-none/$motion" \
  --label "SuperMimic 150k" --label "WBC Preview 175k" --credit "Motion Data by Bones Studio"
```
