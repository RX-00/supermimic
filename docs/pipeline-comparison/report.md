# Choosing a 50 Hz G1 whole-body trajectory tracker

**Existing checkpoint.** Use the accepted SuperMimic 300k GenCoord actor as the starting point in nominal simulation. Publish waypoints at **2 Hz with 0.90 s of preview** on a 50 Hz reference clock. On 20 external eight-second motions with both unchanged and revised plans, it finished 36 of 40 trials and faithfully tracked 20. WBC Zest finished 34 and tracked 13 with the same packets. SuperMimic gained 17.5 percentage points in paired family-balanced success. A 95% percentile interval from resampling the ten source performances within family spans +5 to +30 points. These results support a starting configuration for further testing. The best existing actor failed every jumping trial under the tracking rule. [Paired uncertainty](existing-paired.json) · [Frozen protocol](protocol.md)

**Future training.** Invest the next from-scratch experiment in **WBC Preview** with reference-residual PPO, ten frames of encoder/IMU history, and **2 Hz packets with 0.90 s of preview**. Keep the accepted SuperMimic actor as the baseline. On held-out BONES motions the validation-selected WBC actors tracked 35.0% versus 27.6% for matched GenCoord, a paired advantage of 7.4 percentage points (95% interval +2.2 to +12.6). That advantage took more training and was concentrated in locomotion. At equal GPU time the interval included zero. On external LAFAN, the same WBC and SuperMimic actors passed only 2 and 1 of 120 trials. For a general-purpose tracker, spend the next experiment on broader training-motion coverage and measure transfer on another untouched capture source. The external results do not establish a winner for deployment. [Matched test trials](data/matched-test.csv.gz) · [Shared motion manifest](bones-motions.csv)

## Existing policies on independent motions

A faithful trial finishes and stays within the frozen limits of 0.60 m horizontal pelvis error, 45° heading error and 0.12 m mean pelvis-relative link error. An excursion can last up to 0.30 s, and all excursions together can occupy up to 20% of the scheduled trial. Each family contributes eight trials from two original LAFAN takes, two nonoverlapping crops per take and two plan variants. The two variants are smooth continuation and a mid-motion revision to 75% speed. Counts below use each actor's validation-selected interface. Path, heading and pose are means through the observed terminal state, averaged equally across families. Coverage includes lost time after a fall. Tight and loose scores apply 0.75× and 1.25× spatial tolerances. [Per-trial test data](data/existing-test.csv.gz) · [Per-trial validation data](data/existing-validation.csv.gz) · [Validation selection](existing-selection.json)

| Controller | Planner rate / preview | Faithful / 40 | Finished / 40 | Coverage | Path m | Heading ° | Pose m | Tight / loose passes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic 300k | 2 Hz / 0.90 s | 20 | 36 | 93.8% | 0.304 | 3.9 | 0.031 | 14 / 24 |
| WBC Zest v12 | 2 Hz / 0.90 s | 13 | 34 | 91.5% | 0.479 | 12.8 | 0.040 | 8 / 15 |
| WBC G1 v12 | 2 Hz / 0.30 s | 4 | 31 | 90.5% | 0.973 | 35.4 | 0.044 | 2 / 4 |

| Faithful / 8 | Locomotion | Turns | Floor and get-ups | Coordinated upper body | Jumping |
|---|---:|---:|---:|---:|---:|
| SuperMimic 300k | 6 | 6 | 2 | 6 | 0 |
| WBC Zest v12 | 0 | 4 | 2 | 5 | 2 |
| WBC G1 v12 | 0 | 2 | 0 | 2 | 0 |

WBC Zest had the best jumping result. Its lower CPU inference cost may also matter onboard. Mean per-trial 95th-percentile sensor-assembly plus inference times were 2.99 ms for SuperMimic, 0.23 ms for Zest and 0.30 ms for G1. Across the selected trials SuperMimic exceeded 20 ms twice in 15,010 calls (maximum 32.44 ms), while both WBC actors stayed below 20 ms. Runs used the workstation CPU with other processes active. These figures exclude sensor transport, actuator communication and real-time scheduling overhead. Measured consecutive joint-position RMS changes were 0.026, 0.031 and 0.032 rad, respectively. Mean fractions of torque commands beyond the nominal envelope before clipping were 0.04%, 0.21% and 0.36%. [Per-trial timing, motion and saturation](data/existing-test.csv.gz)

At 2 Hz, shortening SuperMimic's preview from 0.90 to 0.30 s reduced faithful tracking from 20 to 2 of 40. Even with 0.90 s packets, late in an update interval the actor cannot see its full native future window. The planner publishes joint positions and velocities and pelvis orientations on a 20 ms grid. The actor uses ten samples at offsets 0, 5, …, 45 ticks from the current controller time. The consumer retains the latest packet, holds its last pose and zeros velocities beyond its published end. A new packet replaces the previous one at its publication tick. WBC G1 and Zest consume the current reference sample and require reference torso height, gravity direction, linear and angular velocity plus joint positions. Derive torso fields from the same commanded trajectory through forward kinematics. [Planner implementation](https://github.com/RX-00/wbc-mjlab/blob/dcf0c00/scripts/comparison/planner.py)

At the selected settings, continuation / slowdown success counts out of 20 were 10 / 10 for SuperMimic, 7 / 6 for Zest and 2 / 2 for G1. In each pair, recorded actions and physical states were identical until the revision. Eighteen of 20 SuperMimic and Zest pairs and 17 G1 pairs reached the new packet. Over the remaining common observed frames, the median change in mean path error from slowing was +0.009 m for SuperMimic, −0.021 m for Zest and −0.023 m for G1. [Paired revision records](data/existing-revisions.csv) In a supplementary paired validation test, both eligible finalists also tracked a newly published transition to a planted pose on a turn and an exercise. Playback speed ramped to zero over one second, then the planner held the pose with zero commanded velocity. The two references had low terminal pelvis speed and feet near the ground. [Transition trials](data/transition.csv) · [Reference identities](transition-motions.csv)

Across 40 trials, median / 90th percentile of per-trial mean horizontal error were 0.243 / 0.505 m for SuperMimic, 0.343 / 1.016 m for Zest and 0.786 / 1.724 m for G1. The corresponding heading errors were 2.1° / 5.2°, 10.6° / 24.4° and 26.1° / 83.3°. Pose errors were 0.025 / 0.037 m, 0.038 / 0.055 m and 0.042 / 0.068 m. Raw errors describe observed frames, including each terminal state. A short fall can have small errors on these measures and still scores zero success.

## Matched training on 640 shared BONES motions

SuperMimic trains a GenCoord dynamics model and policy with the accepted sensor-only recipe. WBC Preview trains a model-free PPO policy that outputs corrections to the commanded joint targets. Both use the same sensor history, planner fields, five training families and test conditions. Each row below pools three independent training seeds. BONES contributes 83 screened test clips per seed, and LAFAN contributes 20 crops from ten external source performances. Each motion runs twice, first with an unchanged plan and then with a mid-motion slowdown. Success, coverage, errors and sensitivity scores weight the five families equally. The pass and finish columns give raw counts. Errors cover observed frames through termination. An early fall always fails. [Raw validation trials](data/matched-validation.csv.gz) · [Raw test trials](data/matched-test.csv.gz) · [Frozen scoring and selection](protocol.md)

At 2 Hz with 0.90 s of preview, WBC’s peak BONES advantage survived both tighter and looser spatial limits. Its locomotion success reached 40.0% versus 5.0% for matched GenCoord. GenCoord did better on jumps (47.6% versus 40.5%). Both scored zero on floor motions. On LAFAN, SuperMimic finished more often (83 versus 58 of 120 at the validation-selected weights), but usually missed the commanded path. An improvement confined to BONES would leave the deployment question open.

| Test set at 0.90 s | Validation-selected actor | Locomotion | Turns | Floor | Upper body | Jumping |
|---|---|---:|---:|---:|---:|---:|
| BONES | SuperMimic | 5.0% | 9.8% | 0.0% | 75.6% | 47.6% |
| BONES | WBC Preview | 40.0% | 17.6% | 0.0% | 76.9% | 40.5% |
| LAFAN | SuperMimic | 0.0% | 4.2% | 0.0% | 0.0% | 0.0% |
| LAFAN | WBC Preview | 0.0% | 0.0% | 0.0% | 8.3% | 0.0% |

### Planner and held-out scores

Both pipelines’ nine-setting external validation grids peaked at only 1.7%. The frozen five-point tie rule therefore selected the cheapest interface, 2 Hz / 0.10 s, with **zero validation success** for both. This rule can select a short horizon when all settings perform poorly. With their selected weights, extending the common preview from 0.10 to 0.90 s raised BONES success from 17.9% to 35.0% for WBC and from 17.4% to 27.6% for SuperMimic. Use 0.90 s as the starting design for training. A transferable minimum preview remains unresolved. [GenCoord checkpoints and planner grid](supermimic-selection.json) · [WBC checkpoints and planner grid](wbc-selection.json)

| Checkpoints | Preview s | Test set | Actor | Family success | Passes | Finished | Coverage | Path m | Heading ° | Pose m | Tight / loose |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal cost | 0.90 | BONES | SuperMimic | 27.5% | 115 / 498 | 390 / 498 | 87.4% | 0.506 | 14.3 | 0.057 | 24.3% / 30.3% |
| Equal cost | 0.90 | BONES | WBC Preview | 28.9% | 124 / 498 | 408 / 498 | 89.1% | 0.484 | 18.2 | 0.055 | 24.1% / 31.7% |
| Equal cost | 0.90 | LAFAN | SuperMimic | 2.5% | 3 / 120 | 74 / 120 | 77.9% | 0.888 | 10.5 | 0.061 | 0.0% / 5.0% |
| Equal cost | 0.90 | LAFAN | WBC Preview | 4.2% | 5 / 120 | 56 / 120 | 68.6% | 0.809 | 15.1 | 0.055 | 0.8% / 6.7% |
| Equal cost | 0.10 | BONES | SuperMimic | 18.0% | 71 / 498 | 368 / 498 | 84.5% | 0.827 | 22.6 | 0.083 | 15.3% / 18.2% |
| Equal cost | 0.10 | BONES | WBC Preview | 18.1% | 72 / 498 | 332 / 498 | 81.5% | 0.615 | 28.3 | 0.076 | 15.3% / 20.3% |
| Equal cost | 0.10 | LAFAN | SuperMimic | 1.7% | 2 / 120 | 84 / 120 | 83.0% | 1.300 | 20.2 | 0.081 | 0.0% / 2.5% |
| Equal cost | 0.10 | LAFAN | WBC Preview | 0.0% | 0 / 120 | 55 / 120 | 67.7% | 0.970 | 25.7 | 0.073 | 0.0% / 0.0% |
| Validation peak | 0.90 | BONES | SuperMimic | 27.6% | 115 / 498 | 382 / 498 | 86.5% | 0.530 | 14.8 | 0.060 | 24.9% / 29.9% |
| Validation peak | 0.90 | BONES | WBC Preview | 35.0% | 160 / 498 | 413 / 498 | 89.5% | 0.394 | 15.0 | 0.047 | 28.5% / 41.5% |
| Validation peak | 0.90 | LAFAN | SuperMimic | 0.8% | 1 / 120 | 83 / 120 | 82.8% | 1.004 | 10.7 | 0.061 | 0.0% / 1.7% |
| Validation peak | 0.90 | LAFAN | WBC Preview | 1.7% | 2 / 120 | 58 / 120 | 72.2% | 0.778 | 14.6 | 0.050 | 0.0% / 5.0% |
| Validation peak | 0.10 | BONES | SuperMimic | 17.4% | 69 / 498 | 370 / 498 | 84.3% | 0.833 | 22.5 | 0.084 | 15.3% / 19.0% |
| Validation peak | 0.10 | BONES | WBC Preview | 17.9% | 71 / 498 | 286 / 498 | 77.0% | 0.490 | 26.5 | 0.072 | 15.4% / 19.7% |
| Validation peak | 0.10 | LAFAN | SuperMimic | 1.7% | 2 / 120 | 81 / 120 | 81.7% | 1.348 | 18.7 | 0.081 | 0.0% / 1.7% |
| Validation peak | 0.10 | LAFAN | WBC Preview | 0.0% | 0 / 120 | 55 / 120 | 69.4% | 0.933 | 24.6 | 0.070 | 0.0% / 0.8% |

The intervals resample three paired training seeds and source performances within each family 10,000 times. Both plan variants and all crops from each sampled source stay together. With only two external takes per family the external intervals have coarse resolution. The two test sources answer different questions and are reported separately. [Paired bootstrap implementation](../../scripts/comparison/paired_interval.py) · [Equal-cost BONES interval](data/budget-interval-bones.json) · [Equal-cost external interval](data/budget-interval-lafan.json)

| Checkpoints | Preview s | Test set | WBC minus SuperMimic, pp | Paired 95% interval, pp |
|---|---:|---|---:|---:|
| Equal cost | 0.90 | BONES | +1.4 | -3.6 to +6.1 |
| Equal cost | 0.90 | LAFAN | +1.7 | -6.7 to +9.2 |
| Equal cost | 0.10 | BONES | +0.1 | -2.3 to +2.0 |
| Equal cost | 0.10 | LAFAN | -1.7 | -6.7 to +0.0 |
| Validation peak | 0.90 | BONES | +7.4 | +2.2 to +12.6 |
| Validation peak | 0.90 | LAFAN | +0.8 | -3.3 to +6.7 |
| Validation peak | 0.10 | BONES | +0.5 | -4.3 to +5.8 |
| Validation peak | 0.10 | LAFAN | -1.7 | -6.7 to +0.0 |

<details>
<summary>Held-out faithful tracking by training seed</summary>

| Checkpoints at 0.90 s | Test set | Actor | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---:|---:|---:|
| Equal cost | BONES | SuperMimic | 27.8% | 26.7% | 27.9% |
| Equal cost | BONES | WBC Preview | 29.6% | 29.5% | 27.7% |
| Equal cost | LAFAN | SuperMimic | 0.0% | 5.0% | 2.5% |
| Equal cost | LAFAN | WBC Preview | 7.5% | 0.0% | 5.0% |
| Validation peak | BONES | SuperMimic | 28.0% | 25.0% | 29.9% |
| Validation peak | BONES | WBC Preview | 37.5% | 31.0% | 36.6% |
| Validation peak | LAFAN | SuperMimic | 0.0% | 0.0% | 2.5% |
| Validation peak | LAFAN | WBC Preview | 5.0% | 0.0% | 0.0% |

</details>

### Checkpoint selection, compute and stability

For each seed, choose the checkpoint with the highest family-balanced BONES validation success averaged over the two frozen 5 Hz schedules (0.30 / 0.90 s). The peak-hour column gives allocated time up to that checkpoint, including time spent before WBC seed 44 restarted. The equal-cost column gives the paired training budget used for the equal-cost test above. SuperMimic reached 300k in about 14.2 GPU-hours. WBC’s nearest saved checkpoints were at 45k, within 0.22 GPU-hours of their partners. [Exact budgets](data/gpu-budgets.json) · [Per-schedule metrics and checkpoint hours](data/matched-schedules.csv.gz)

| Actor | Seed | Selected iteration | Validation success | GPU-h at peak | Last iteration | Last validation | Equal-cost GPU-h |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 42 | 150,000 | 33.9% | 7.14 | 300,000 | 32.9% | 14.25 |
| SuperMimic | 43 | 50,000 | 41.9% | 2.38 | 300,000 | 30.8% | 14.21 |
| SuperMimic | 44 | 200,000 | 43.1% | 9.49 | 300,000 | 38.7% | 14.23 |
| WBC Preview | 42 | 175,000 | 46.5% | 55.03 | 199,999 | 46.2% | 14.15 |
| WBC Preview | 43 | 175,000 | 45.7% | 56.09 | 199,999 | 42.2% | 14.43 |
| WBC Preview | 44 | 199,999 | 54.6% | 62.89 | 199,999 | 54.6% | 14.05 |

Full WBC allocations were 62.89, 64.10 and 62.89 GPU-hours for seeds 42, 43 and 44. Complete runs averaged roughly 3,100–3,200 PPO iterations per GPU-hour. SuperMimic averaged about 21,100 collection iterations per GPU-hour. Each trainer performs different work per iteration. Both used one fixed recipe across three seeds. WBC additionally used a 10-iteration smoke job and a 200-iteration workstation timing probe. Training seed 44 crashed at iteration 101,364 and resumed from 100,000 with restored optimizer and sampling statistics and fresh simulator episodes. Its cost includes the lost updates. All six final training runs produced their requested checkpoint. [GPU process, command and exit records](data/training-records.json) · [Recovery and reproduction](reproduce.md)

![Family-balanced validation success versus RTX 5090 hours for GenCoord, WBC Preview and the separate million-iteration run](learning-curves.png)

Diamonds mark the original BONES validation-selected checkpoints. Crosses are additional seed-44 WBC measurements from already-saved late checkpoints, evaluated after selection. The first two panels use the same BONES criterion. The last panel also shows external validation at 2 Hz / 0.90 s.

### Does longer training help?

A fresh **sensor-only GenCoord seed 42** ran for **1,000,000 iterations (47.27 GPU-hours)** on the same 640 motions, with the original learning-rate schedule. Compare 300k and 1M within this run. BONES moved from **37.5% to 40.0%**, below the **47.2%** reached at 50k. External validation was **0.0% at both 300k and 1M**. Its highest external score was 2.5%. The other three 300k GenCoord runs also peaked before their endpoints. Extending this recipe alone has shown no sustained transfer gain. The earlier 5090 branch did train million-iteration GenCoord and MaxCoord baselines using privileged simulator state. Its accepted sensor-only actor trained for 300k on 129,491 clips. [Historical checkpoints and observation settings](../policies.md) · [Single-seed duration curve](data/duration-curve.json)

WBC seeds 42 and 43 peaked at 175k and finished below their peaks. Seed 44 rose from 45.6% at 175k to 54.6% at its last checkpoint. Four extra validation milestones put that endpoint in context. BONES reached 54.6% at 195k and stayed at 54.6% at 199,999. Across those same two checkpoints external validation fell from 7.5% to zero. The late gain on BONES appeared twice, while external tracking did not improve consistently. These runs establish the best observed checkpoints and a short flat interval for seed 44. They do not locate the maximum attainable with additional compute or training data.

<details>
<summary>Supplemental validation scores by checkpoint</summary>

| Diagnostic | Iteration | GPU-hours | BONES success | External LAFAN success |
|---|---:|---:|---:|---:|
| SuperMimic 1M | 10,000 | 0.49 | 35.0% | 0.0% |
| SuperMimic 1M | 50,000 | 2.38 | 47.2% | 0.0% |
| SuperMimic 1M | 100,000 | 4.75 | 38.2% | 0.0% |
| SuperMimic 1M | 150,000 | 7.12 | 35.8% | 2.5% |
| SuperMimic 1M | 200,000 | 9.48 | 40.5% | 0.0% |
| SuperMimic 1M | 250,000 | 11.84 | 38.1% | 0.0% |
| SuperMimic 1M | 300,000 | 14.20 | 37.5% | 0.0% |
| SuperMimic 1M | 400,000 | 18.93 | 36.8% | 0.0% |
| SuperMimic 1M | 500,000 | 23.65 | 39.1% | 0.0% |
| SuperMimic 1M | 650,000 | 30.73 | 37.1% | 2.5% |
| SuperMimic 1M | 800,000 | 37.83 | 41.9% | 0.0% |
| SuperMimic 1M | 1,000,000 | 47.27 | 40.0% | 0.0% |
| WBC late checkpoints | 180,000 | 56.64 | 46.1% | 0.0% |
| WBC late checkpoints | 185,000 | 58.20 | 41.8% | 0.0% |
| WBC late checkpoints | 190,000 | 59.76 | 46.0% | 2.5% |
| WBC late checkpoints | 195,000 | 61.33 | 54.6% | 7.5% |

</details>

Both diagnostics use validation only. The WBC late checkpoints are a post-selection check of a rising endpoint. They have no role in selecting the published held-out test actors. [Diagnostic per-trial scores](data/diagnostic-validation.csv.gz) · [Diagnostic checkpoints and hours](data/validation-diagnostics.json)

## Sensor eligibility and common simulation

| Actor | Command and onboard inputs | Decoding and eligibility |
|---|---|---|
| SuperMimic GenCoord | Ten frames of projected gravity, pelvis gyro, joint encoder positions and velocities, and past actions. Goal includes target joints, joint velocities and target pelvis orientations expressed relative to **current** pelvis attitude. | Default joint targets plus scaled network action. Eligible with estimated attitude and known initial alignment. |
| WBC G1 and Zest | Commanded torso quantities and joint positions. Measured pelvis gyro, projected gravity, joint position relative to default, velocity and previous action. | Residual on reference joint targets. Both eligible. Zest changes the training recipe. |
| WBC G1-SE and Zest-SE | World-frame anchor translation error, orientation error and an ideal base linear velocity enter the saved actor. | Requires a validated state estimator. Native diagnostic results only. |
| WBC G1-EE and EE-SE | Wrist and ankle targets incorporate the **actual** torso position and orientation. EE-SE also uses anchor errors and base velocity. | Default-relative joint targets. Requires additional estimation even for the EE actor without SE. |
| WBC Preview, matched | Same ten-frame proprioceptive history and 640 reference values as matched GenCoord. | Reference-residual PPO actor. Native action parity checked for each evaluated checkpoint. |

The common scene uses the archived nominal v12 G1, 2.5 ms physics, eight physics steps per action, common contact settings, joint ordering, reference velocities, starting pose and fall rules. Each policy retains its gains, target offsets, action scales and history order. The adapter integrates a simulated pelvis gyro at 400 Hz from a commanded starting alignment, estimates gravity by rotating the world gravity vector, and reads joint encoders. The evaluator uses true body positions for scoring. Hardware work includes initial heading alignment, IMU-to-pelvis calibration, gyro drift and impacts, timing, foot slip and actuator validation. Short simulated trials do not establish long-duration absolute path tracking with these sensors. [Arena and adapters](https://github.com/RX-00/wbc-mjlab/blob/dcf0c00/scripts/comparison/common.py)

On archived native states the maximum absolute action error was 0.00000382 for the accepted actor (512 frames), 0.00000430 for G1 (1,089 samples) and 0.00000334 for Zest (1,075). The matched WBC preview seed-42 checkpoint at iteration 45,000 differed by at most 0.00000126 on five sampled observations from a 201-step crouch turn. With identical native starting states, full preview and ideal attitude, the first action matched within 0.0000014. During the following two seconds the common and native joint trajectories diverged by 0.027 rad RMS on a SuperMimic jump/landing and 0.062 rad RMS on a WBC dance. Contact simulation and integration remain consequential despite action parity. In a separate gyro-only replay the jump finished at 2 Hz with 0.90 s preview and fell with 0.10 s. [Paired closed-loop controls](closed-loop-controls.json)

## Native reproduction and exposure

The accepted SuperMimic weights scored 0.959812 and 0.959813 equal-clip normalized return in two fresh processes, with 5 and 3 failures among 129,491 **training clips**. The WBC repeats used the same six source manifests and checkpoint hashes as the archived corrected v12 campaign. The table counts full native **training takes** and three ten-trial start segments combined. Each cell gives original / repeat. Native returns are specific to the training interface. [SuperMimic records](native-supermimic.csv) · [All 240 paired WBC trials](native-wbc.csv) · [Accepted 300k source and reproduction details](../../REPRODUCTION_5090.md)

| WBC configuration | Full takes / 10 | Segments / 30 |
|---|---:|---:|
| G1 | 8 / 8 | 26 / 26 |
| Zest | 8 / 8 | 27 / 27 |
| SE | 8 / 7 | 26 / 26 |
| Zest-SE | 8 / 8 | 26 / 26 |
| EE | 7 / 7 | 26 / 26 |
| EE-SE | 7 / 7 | 26 / 26 |

Three GPU terminal-state repeatability checks were unresolved in the v12 campaign. The SE full-take change also shows that identical weights and data need not reproduce every fall. The deployment ranking uses paired trials in a common CPU MuJoCo arena. [Corrected campaign evidence](https://github.com/RX-00/wbc-mjlab/blob/36d7bac/docs/investigations/2026-10-26-stability/corrected-campaign-results.rst)

The matched BONES set contains 128 train, 20 validation and 20 test motions per family before the overlap screen. Performers and motion templates are partitioned before training. All 840 BONES motions occur in the accepted actor's library. There are 194 distinct BONES performers in train, 32 in validation and 29 in test, with no performer shared across partitions. LAFAN uses an independent source and a hashed full-length G1 retarget with disjoint validation/test performers and takes. Its 30 Hz joint positions and translations are linearly interpolated and rotations use spherical interpolation onto the 50 Hz clock. WBC saw other LAFAN takes during original training. All ten local WBC native motion file digests matched the data recorded for all six corrected checkpoints. Confirmed archive membership, the kinematic overlap screen and its limits are documented. [BONES manifest](bones-motions.csv) · [LAFAN manifest](lafan-motions.csv) · [Split and screening protocol](protocol.md) · [BFM-Zero retarget source](https://github.com/RX-00/BFM-Zero/tree/b87916f52d3d9e6eeba484f5e80851a235191837)

Training data includes **Motion Data by Bones Studio**. Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement. [Motion Data by Bones Studio](https://bones.studio/)

## Synchronized playback

Both panels share a camera, a 50 Hz clock and the cyan commanded pose. Left is accepted SuperMimic, right is WBC Zest. All examples below use 2 Hz updates and 0.90 s of preview. These BONES illustrations were **seen in accepted SuperMimic training** and are separate from the LAFAN test table. A fallen panel freezes at its terminal state with its last measured errors while the common reference continues. Within each family the example is the paired success nearest the median paired mean path error. Floor has no paired success, so it shows the median example among single-controller successes. [Selection records and trace hashes](videos/index.json)

| Example | What to watch for |
|---|---|
| [Walking start, hands behind back](videos/locomotion.mp4) | Both pass. The hands stay near the reference while the feet initiate the step. |
| [270° jogging turn](videos/turns.mp4) | Both pass. Watch the planted foot and pelvis heading through the turn. |
| [Crawl through a turn](videos/floor.mp4) | Both finish. SuperMimic passes and Zest averages 0.69 m from the commanded path. |
| [Upper-body gesture](videos/upper_body.mp4) | Both pass the small-amplitude gesture. Mean path errors are 0.01 and 0.04 m. |
| [360° turning jump](videos/jumping.mp4) | Both pass this BONES example. Watch the heading on landing. The independent jumping family was harder. |
| [Revised running start](videos/revision.mp4) | Both pass. The timestamp marks the packet that revises playback speed. Selected for the greatest commanded joint travel after revision among paired successes. |
| [Dance turn ending in a fall](videos/fall.mp4) | SuperMimic passes. Zest terminates early. This pair has the largest coverage difference among motions where only one fell. |
| [Completed dance turn with drift](videos/drift.mp4) | Both finish. Zest averages 1.68 m from the reference and fails tracking. Selected for the largest individual mean path error among completed pairs. |

[Reproduction commands, checkpoint identities, machines and logs](reproduce.md)

### Equal-cost videos of matched seed 42

These BONES test motions passed the matched overlap screen. Left is from-scratch SuperMimic at 14.25 GPU-hours, right is WBC Preview at 14.15 GPU-hours. Both receive 2 Hz updates with 0.90 s of preview. Each caption identifies an outcome under the primary tracking rule. [Selection and trace identities](videos-matched/index.json)

| Motion | Paired outcome |
|---|---|
| [Hands-behind-back walking stop](videos-matched/locomotion.mp4) | Both finish. WBC passes. SuperMimic averages 0.75 m from the path. |
| [270° jogging turn](videos-matched/turns.mp4) | Both finish. SuperMimic passes and WBC exceeds tolerance during the turn. |
| [Turning jump](videos-matched/jumping.mp4) | Both pass. Watch the feet and pelvis orientation on landing. |
| [Upper-body gesture](videos-matched/upper_body.mp4) | Both pass with about 0.03 m mean path error. |
| [Running start with a speed revision](videos-matched/revision.mp4) | Both pass after the new speed packet. |
| [180° crawl](videos-matched/fall.mp4) | Neither passes. SuperMimic falls. WBC finishes but averages 1.16 m from the commanded path. |
| [Completed walking trial with drift](videos-matched/drift.mp4) | Largest individual mean path error among pairs that finish. The feet keep moving while the path separates from the reference. |

### Where the validation-selected policies differed

These unchanged BONES test trials use seed 42, 2 Hz packets and 0.90 s preview. SuperMimic at 150k is on the left, WBC Preview at 175k on the right. Within each family shown, select trials where only the named actor passes and take the one nearest the median paired mean path error. These examples illustrate disagreements. The family table above gives their frequency.

| Motion | Outcome |
|---|---|
| [Running stop through a 180° turn](videos-peaks/locomotion.mp4) | Both finish. WBC tracks the turn with 0.35 m mean path error. SuperMimic drifts to 0.97 m mean error. |
| [360° turning jump](videos-peaks/jumping.mp4) | SuperMimic completes the landing and passes. WBC falls before the end. Its 0.27 m mean path error covers only the observed trajectory. |
