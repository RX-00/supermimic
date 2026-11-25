# Choosing a 50 Hz G1 whole-body trajectory tracker

**Existing checkpoint.** Use the accepted SuperMimic 300k GenCoord actor as the starting point in nominal simulation. Publish waypoints at **2 Hz with 0.90 s of preview** on a 50 Hz reference clock. On 20 external eight-second motions with both unchanged and revised plans, it finished 36 of 40 trials and faithfully tracked 20. WBC Zest finished 34 and tracked 13 with the same packets. SuperMimic gained 17.5 percentage points in paired family-balanced success. A 95% percentile interval from resampling the ten source performances within family spans +5 to +30 points. These results support a starting configuration for further testing. The best existing actor failed every jumping trial under the tracking rule. [Paired uncertainty](existing-paired.json) · [Frozen protocol](protocol.md)

**Future training.** The matched three-seed comparison is in progress. The accepted actor trained on 129,491 clips. Both from-scratch pipelines train on the same 640 clips. The accepted actor's lead cannot establish which algorithm to invest in. All three matched SuperMimic seeds completed 300,000 collection iterations. The WBC preview candidate uses the same sensor history and reference fields. WBC seeds 42 and 43 completed 200k iterations. Seed 44 resumed from its saved 100k checkpoint following a process crash. A separate 1M-iteration SuperMimic seed-42 run is testing sensitivity to duration on the same training and validation motions. [Checkpoint selection and SuperMimic curves](supermimic-selection.json) · [Shared motion manifest](bones-motions.csv)

## Existing policies on independent motions

Each family contributes eight trials from two original LAFAN takes, two nonoverlapping crops per take and two plan variants. The two variants are smooth continuation and a mid-motion revision to 75% speed. Counts below use each actor's validation-selected interface. Path, heading and pose are means through the observed terminal state, averaged equally across families. Coverage includes lost time after a fall. Tight and loose scores apply 0.75× and 1.25× spatial tolerances. [Per-trial test data](data/existing-test.csv.gz) · [Per-trial validation data](data/existing-validation.csv.gz) · [Validation selection](existing-selection.json)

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

## Matched training evidence available November 23

Under the frozen selection rule, the best BONES validation checkpoints for SuperMimic were 150k (seed 42), 50k (43) and 200k (44). Their five-family success scores averaged over both selection schedules were 33.9%, 41.9% and 43.1%. All three last checkpoints scored below their own peak. On external validation even the best packet setting for this group passed fewer than 5% of trials. The tie rule selected 2 Hz / 0.10 s at zero observed success. No setting demonstrated adequate external tracking for these three matched actors. [Learning curves and planner grid](supermimic-selection.json)

The table compares the same approximately 14.2 GPU-hour budget and the same 2 Hz / 0.90 s packets for the two seeds with WBC checkpoints available. Values are held-out family-balanced tracking success. BONES is independent of both matched training runs. External LAFAN tests transfer to a different capture and retargeting pipeline. Each pair uses identical clips and revisions.

| Seed | SuperMimic / WBC GPU-hours | BONES SuperMimic / WBC | External SuperMimic / WBC |
|---|---:|---:|---:|
| 42 | 14.25 / 14.15 | 27.8% / 29.6% | 0.0% / 7.5% |
| 43 | 14.21 / 14.43 | 26.7% / 29.5% | 5.0% / 0.0% |

The WBC-minus-SuperMimic difference at this budget is +2.3 percentage points on BONES (paired 95% interval −2.2 to +6.8) and +1.25 points on LAFAN (−10.0 to +12.5). The external difference changes sign between seeds. These intervals resample two paired training seeds and source performances within family. [BONES interval](data/budget-interval-bones.json) · [LAFAN interval](data/budget-interval-lafan.json)

On the independent jumping family even the accepted legacy controller struggled. The remaining WBC seed and the comparison at validation-selected checkpoints are needed for the investment decision. [Matched validation trials](data/matched-validation.csv.gz) · [Matched test trials available so far](data/matched-test.csv.gz) · [GPU-hour learning curves and per-schedule summaries](data/matched-schedules.csv.gz)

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
