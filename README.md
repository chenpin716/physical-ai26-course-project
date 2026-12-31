# Improving Demonstration Data from Evaluation Feedback: Imitation Learning for Cutlery Arrangement

[繁體中文](README_zh.md) | **English**

Physical AI 2026 course project, Entry Level. Task: Cutlery Arrangement.

This document covers the Entry Level. For the Advanced Level results, see the [advanced-v1-submit branch](https://github.com/chenpin716/physical-ai26-course-project/blob/advanced-v1-submit/results/advanced_v1/README.md).

This project trains a Franka Panda robot arm in Isaac Sim to place a fork on the left side and a knife on the right side of a plate. The work is iterative. We diagnose failures from the evaluation logs, then change the demonstration strategy, add demonstrations, or change the policy model, and evaluate again on the same initial conditions. Over six versions of the demonstration data and two policy models (Diffusion Policy and ACT), success on the public evaluation of the course rose from 0% (0/50) to **98.7% (296/300, 95% confidence interval 96.6–99.5%)**. On our own evaluation, which samples a larger area than the public evaluation, success rose from 32% (16/50) to 98% (49/50).

**Related documents**

| Document | Content |
|---|---|
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Reproducibility checklist: environment, dataset and model versions, commands for each stage, seeds, and expected results |
| [report/eval_logs/](report/eval_logs/) | 24 evaluation logs, 1,200 trials in total |
| [report/repro/](report/repro/) | Raw data: per-trial outcomes, initial conditions of the demonstrations, state-machine experiments, and training loss |
| [report/compute_statistics.py](report/compute_statistics.py) | Recomputes the success rates, confidence intervals, and statistical tests in this document from the raw data |
| [COURSE_README.md](COURSE_README.md) | Original README of the course (installation and tools) |

**Structure**

| Section | Content |
|---|---|
| [1. Task and Evaluation Design](#1-task-and-evaluation-design) | Task definition, observation and action spaces, success criterion, evaluation design, statistical methods, hardware and software |
| [2. Demonstration Data](#2-demonstration-data) | Collection method, the six datasets and their distributions, demonstration strategy, acceptance criteria, data format |
| [3. Model and Training](#3-model-and-training) | ACT architecture, loss function, training settings, training loss |
| [4. Results](#4-results) | Data quality verification, public evaluation, effect of each change, failure analysis |
| [5. Discussion](#5-discussion) | Main findings, limitations, future work |
| [6. Work Distribution](#6-work-distribution), [7. Public Resources](#7-public-resources) | Contributions of the members, datasets, model, and code |

## Quick Reproduction

1. Create the two Python environments `.venv` and `.venv-sim` as described in [Getting Started](docs/getting_started.md).
2. Download the final model in the project root:

   ```bash
   .venv/bin/hf download chenpin716/act-cutlery-v6 --local-dir checkpoints/act-cutlery-v6
   ```

3. Run the public evaluation (seed 42, 50 trials):

   ```bash
   source scripts/sim_env.sh
   python scripts/rollout.py --task=eval/cutlery_arrangement_eval.py --policy_type=lerobot-act \
     --policy_checkpoint_path=checkpoints/act-cutlery-v6 \
     --device=cuda --enable_cameras --headless --eval_rounds=50 --num_envs=4 --seed=42
   ```

The expected result is 49/50. Simulation and inference are not fully deterministic, so a repeated run can differ by 1–2 trials (see [Section 5.2](#52-limitations)). For the other seeds, data verification, retraining, and data collection, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

---

## 1. Task and Evaluation Design

### 1.1 Task Definition

The task is `HCIS-CutleryArrangement-SingleArm-v0`. A seven-joint Franka Panda arm must pick up a fork and a knife from a table and place them on the left and right sides of a plate. The initial position of the plate is fixed. At the start of each trial, the positions of the fork and the knife, the lighting, and the wording of the text instruction are sampled at random. The policy observes the scene through two cameras (Figure 1).

![Input images of the policy](report/figures/env_cameras_en.png)

**Figure 1. Input images of the policy.** (a) Front camera; (b) wrist camera. Both have a resolution of 480 × 640. The front camera faces the robot, so left and right in its image are opposite to the left and right of the robot. In this document, left and right are always from the viewpoint of the robot.

### 1.2 Observation and Action Spaces

Table 1 lists the observations and actions of the policy. The control frequency is 60 Hz.

**Table 1. Observation and action spaces**

| Type | Content | Dimension |
|---|---|---|
| Observation: images | RGB images from the front and wrist cameras | 480 × 640 × 3 each |
| Observation: joint state | 7 arm joint angles (rad) and 2 gripper finger positions (m) | 9 |
| Action | 7 target arm joint angles (rad) and 1 gripper command (negative closes; otherwise opens) | 8 |

The text instruction refers to the utensils by name (fork, knife) or by color (pink object, orange object). Neither of the two policy models in this work takes the instruction as input.

### 1.3 Coordinate System and Success Criterion

The origin is the initial position of the plate center. The x axis points to the right of the robot and the y axis points away from the robot, both in centimeters (Figure 2). The corresponding world coordinates in the simulator are (7.00 + x/100, 2.90 + y/100) m. The robot base is at (0, −50). The position of a utensil is the origin of its 3D model.

Let (*x*<sub>f</sub>, *y*<sub>f</sub>) and (*x*<sub>k</sub>, *y*<sub>k</sub>) be the horizontal displacements of the fork and the knife from the **current** position of the plate. The success criterion is

```math
|x_f + 12| \leq 5, \quad |y_f| \leq 5, \quad |x_k - 12| \leq 5, \quad |y_k| \leq 5
```

Both utensils must therefore be inside their target regions **at the same time**. Each target region is a 10 cm square centered 12 cm to the left or right of the plate. If the plate is pushed during a trial, the target regions move with it. The time limit is 40 s. When the condition first becomes true, the evaluation stops the trial and counts it as a success; a trial that reaches the time limit is a failure. The criterion does not check whether the utensils stay inside the target regions after the gripper releases them. [Section 5.2](#52-limitations) discusses the consequence.

![Coordinate system, start ranges, and target regions](report/figures/layout_en.png)

**Figure 2. Coordinate system, sampling ranges of the start positions, and target regions (top view).** Solid lines: public range. Dashed lines: extended range. Dotted lines: default collection range of the course. Green squares: target regions of the success criterion.

### 1.4 Evaluation Design

We use three evaluations (Table 2): the public evaluation provided by the course and two diagnostic evaluations of our own.

**Table 2. Start positions in the three evaluations**

| Evaluation | Knife start (cm) | Fork start (cm) | Purpose |
|---|---|---|---|
| **Public** (provided) | x −10 to 0, y 20 to 30 | x 0 to 10, y 10 to 20 | Main result |
| **Extended-range** (ours) | x −25 to 0, y 10 to 30 | x 0 to 15, y 10 to 20 | Tests performance outside the public range |
| **Close-range** (ours) | Same as public | Same as public, with the displacement from the knife to the fork limited to Δx 2 to 8 and Δy −12.5 to −4 | Tests the failure configuration of [Section 4.6](#46-close-range-configurations-failure-analysis-and-improvement) |

- The three evaluations share the lighting range (intensity 2,500–8,000, color temperature 3,000–6,500 K), the proportion of instruction wording (50% names, 50% colors), the time limit, and the success criterion. The two utensils always start at least 8 cm apart.
- Each evaluation seed gives 50 trials. The two evaluations of our own use only seed 42. The seed fixes the initial conditions of every trial. Under the same evaluation and seed, different models therefore face identical initial conditions and can be compared in pairs.
- The course evaluation file [eval/cutlery_arrangement_eval.py](eval/cutlery_arrangement_eval.py) is **unmodified**. Every evaluation log records the SHA-256 hash of its evaluation file for verification. Our own evaluations are copies of this file in which only the task name and the sampling of the start positions differ ([report/selfmade_eval/](report/selfmade_eval/)). Their results are diagnostic and are not reported as course scores.
- Trained models are named "model-dataset": ACT-V5 is ACT trained on dataset V5, and DP-V3 is Diffusion Policy trained on dataset V3. [Section 2.2](#22-overview-of-the-datasets) defines datasets V1–V6.

Table 3 lists the seeds of the public evaluation and their use.

**Table 3. Use of the evaluation seeds**

| Seeds | Models | Use |
|---|---|---|
| 42 | All models | Development and comparison of versions |
| 43 | ACT-V3 to ACT-V6 | Development and comparison of versions |
| 44–47 | ACT-V5, ACT-V6 | Independent test for ACT-V5; comparison of versions for ACT-V6 |

Seeds 44–47 were first used after ACT-V5 had been selected and played no part in its development. They are therefore an independent test for ACT-V5. Their failed trials were later used to design dataset V6, so the public result of ACT-V6 is not fully independent of the development process.

### 1.5 Statistical Methods

- **Confidence intervals**: success rates are given with 95% Wilson score intervals [1]. The intervals reflect the uncertainty from the limited number of trials. They do not include the randomness of training.
- **Paired comparisons**: two models or two state-machine settings on the same initial conditions are compared with the two-sided exact McNemar test [2]. We also report how many trials changed from failure to success and from success to failure.
- **Comparisons of two independent groups**: two-sided Fisher exact test.
- **Multiple comparisons**: the p values are not corrected for multiple comparisons and serve only as an indication of the strength of evidence.
- **Definition of "lifted"**: the utensil rises at least 5 cm above its resting height (at 1 s).

`.venv/bin/python report/compute_statistics.py` recomputes these statistics. It needs no simulator, model, or dataset.

### 1.6 Hardware and Software

Data collection, training, and evaluation all ran on one workstation (Table 4).

**Table 4. Hardware and software**

| Category | Item | Specification or version |
|---|---|---|
| Hardware | GPU | NVIDIA RTX 4080 (16 GB), driver 575.64.03 |
| | CPU, memory | Intel Core i7-13700, 32 GB |
| Operating system | | Ubuntu 22.04.4 LTS |
| Data collection and evaluation (`.venv-sim`) | Simulation | Isaac Sim 5.1.0 [3], Isaac Lab 2.3.2 [4], LeIsaac 0.4.0 [5] |
| Data verification and training (`.venv`) | Training framework | LeRobot 0.4.4 [6], PyTorch 2.7.0 (CUDA 12.6) |

---

## 2. Demonstration Data

### 2.1 Collection Method

All demonstrations were generated by the scripted state machine (Table 5).

**Table 5. Collection methods**

| Method | Demonstrations | Share |
|---|---:|---:|
| State machine (scripted demonstrations) | 800 | 100% |
| Keyboard teleoperation | 0 | 0% |
| Other methods | 0 | 0% |

The 800 demonstrations are the total recorded over the six versions. The final dataset V6 contains 400 demonstrations, of which 366 were used for training. We chose the state machine for two reasons: (1) the work requires repeated collection and extension of data, and automatic generation keeps the time cost under control; (2) the motion is defined in code, so the effect of a change can be measured on identical initial conditions.

### 2.2 Overview of the Datasets

Table 6 lists the composition, demonstration strategy, and state-machine success rate of the six datasets.

**Table 6. The six datasets**

| Dataset | Demonstrations | Composition | Demonstration strategy | State-machine success | Both utensils in the public range |
|---|---:|---|---|---:|---:|
| V1 | 100 | Course default range | Original | 100/100 (100%) | 0 |
| V2 | 100 | Extended range | Original | 101/160 (63.1%) | 15 |
| V3 | 200 | 100 extended range, 100 public range | Change A | 204/252 (81.0%) | 108 |
| V4 | 200 | 200 public range | Changes A, B | 203/212 (95.8%) | 200 |
| V5 | 300 | All of V4, 100 extended range | Changes A, B | 104/112 (92.9%) | 211 |
| **V6** | **400** | All of V5, 100 close-range | Changes A, B; the 100 new ones also change C | 105/108 (97.2%) | **306** |

- [Section 2.4.2](#242-changes-to-the-demonstration-strategy) describes changes A, B, and C. Of the close-range demonstrations added in V6, 70 are from the public range and 30 from the extended range.
- **State-machine success** is the number of attempts that meet the acceptance criteria ([Section 2.5](#25-acceptance-criteria-and-reuse-of-existing-data)) divided by the number of attempts. It measures the scripted demonstrator, not the policy. For V5 and V6 it covers only the added part. Collection stops once the target count is reached, so the number of successes can slightly exceed the number of saved demonstrations.
- The sampling ranges and acceptance criteria differ between datasets, so their state-machine success rates should not be compared directly. For comparisons on identical initial conditions, see [Section 4.4](#44-effect-of-the-changes-to-the-demonstration-strategy) and [Section 4.6](#46-close-range-configurations-failure-analysis-and-improvement).
- A tolerance of 0.5 cm applies when deciding whether a utensil is in the public range, because utensils shift slightly when they settle on the table.

### 2.3 Sampling Ranges and Distributions of the Initial Conditions

Table 7 gives the sampling ranges, and Figure 3 shows the resulting distributions of the six datasets.

**Table 7. Sampling ranges of the initial conditions**

| Condition | Course default (V1) | Public range | Extended range |
|---|---|---|---|
| Knife position (cm) | x −25 to −15, y 10 to 20 | x −10 to 0, y 20 to 30 | x −25 to 0, y 10 to 30 |
| Fork position (cm) | x 12 to 15, y 12 to 15 | x 0 to 10, y 10 to 20 | x 0 to 15, y 10 to 20 |
| Light intensity | 4,500–5,500 | 2,500–8,000 | 2,500–8,000 |
| Light color temperature (K) | 5,300–5,900 | 3,000–6,500 | 3,000–6,500 |

The default knife and fork ranges of the course **do not overlap** the public ranges at all. The default lighting range covers only about 3% of the lighting range of the public evaluation. The light intensity is the `intensity` parameter of the rectangular light in the simulator, not an illuminance. All collection settings require the two utensils to start at least 8 cm apart.

![Distributions of the initial conditions of the six datasets](report/figures/data_distribution_en.png)

**Figure 3. Distributions of the initial conditions of the six datasets.** Each point is one demonstration; the black frame is the range of the public evaluation. In V1, all utensils lie outside the public range. V2 has no demonstration with the knife at y > 25.4 cm, for the reason given in [Section 4.4.1](#441-change-a-fixed-lift-target). V4 covers only the public range. V5 and V6 cover both the public range and the area around it.

### 2.4 Demonstration Strategy

#### 2.4.1 Motion Sequence

For each utensil, the state machine runs seven phases (Table 8). One utensil takes 725 steps (12.1 s) and both take 1,450 steps (24.2 s). The target pose of the end effector in each phase is converted to target joint angles by damped least-squares inverse kinematics.

**Table 8. Phases of the state machine**

| Phase | Motion | Steps | Time (s) | Target height | Gripper |
|---:|---|---:|---:|---|---|
| 1 | Move above the utensil | 180 | 3.00 | Utensil + 15 cm | Open |
| 2 | Descend to the grasp height | 130 | 2.17 | Utensil + 8 cm | Open |
| 3 | Close the gripper | 20 | 0.33 | Utensil + 8 cm | Closed |
| 4 | Lift | 160 | 2.67 | Utensil + 20 cm | Closed |
| 5 | Move above the placement point | 170 | 2.83 | Plate + 20 cm | Closed |
| 6 | Descend to the release height | 15 | 0.25 | Plate + 9 cm | Closed |
| 7 | Open the gripper and rise | 50 | 0.83 | Plate + 20 cm | Open |

The target height is the height of the origin of the gripper frame (`panda_hand`) above the origin of the utensil or the plate. The placement points are 10 cm to the left and right of the plate center. The grasp point is shifted 2.5 cm from the origin of the utensil toward the robot base. A random perturbation of ±0.15 rad is added to the yaw of the gripper.

Phase 6 lasts only 0.25 s, so phase 7 begins before the arm reaches the target height, and the utensils actually fall from a greater height. In the 400 demonstrations of V6, both the fork and the knife are released at a median of 6.8 cm above their final height. The median horizontal displacement during the fall is 1.1 cm for the fork and 0.4 cm for the knife, and the maximum is 3.6 and 4.8 cm. The phase durations are the original settings of the course, and we did not change them.

#### 2.4.2 Changes to the Demonstration Strategy

Based on the evaluation results and the failures of the state machine, we made three changes to the demonstration strategy (Table 9).

**Table 9. The three changes to the demonstration strategy**

| Change | First used in | Before | After | Failure addressed |
|---|---|---|---|---|
| **A. Fixed lift target** | V3 | The target is 20 cm above the **current** position of the utensil; it rises together with the utensil in the gripper | The target is 20 cm above the position of the utensil **at the time of the grasp** and is not updated | When the utensil is far away, the arm approaches full extension and fails |
| **B. Pick order** | V4 | Knife first, then fork | Fork first, then knife | The placement point of the knife overlaps the fork that has not yet been moved |
| **C. Grasp point adapted to the knife** | V6 | Fixed grasp point on the fork | When the knife is close, the grasp point moves up to 4 cm further toward the robot base | A gripper finger may collide with the knife handle, so the fork is not grasped |

Change A records the position of the utensil only in the first step of the lift phase:

```python
if self._step_count == 0:
    self._lift_start_pos_w = obj_pos_w
target_pos_w, gripper_cmd = self._phase_lift(self._lift_start_pos_w, num_envs, device)
```

In change C, the additional shift *d* (cm) depends on the initial displacement (Δ*x*, Δ*y*) (cm) from the knife to the fork:

```math
d = 4 \cdot w(\Delta x;\ 1,\ 3,\ 6.5,\ 8) \cdot w(\Delta y;\ -15,\ -11,\ -4,\ 0)
```

Here *w*(*v*; *a*, *b*, *c*, *e*) is a trapezoidal weight. It is 1 on [*b*, *c*], changes linearly on [*a*, *b*] and [*c*, *e*], and is 0 elsewhere. The shift is computed once at the start of the trial. The placement point shifts by the same amount as the grasp point, so the final position of the fork does not change. We use a continuous function instead of a single threshold so that similar initial configurations do not lead to clearly different demonstrated motions.

```python
weight = _fade(gap[:, 0], *_KNIFE_GAP_X) * _fade(gap[:, 1], *_KNIFE_GAP_Y)
return (_FORK_EXTRA_RETREAT * weight).unsqueeze(-1)
```

### 2.5 Acceptance Criteria and Reuse of Existing Data

The state machine can fail, so only demonstrations that meet the acceptance criteria are saved. The criteria are checked at the end of the demonstration, after both utensils have been released.

- **V1**: both utensils are within a horizontal distance of 15 cm from the plate center, with the fork on the left and the knife on the right (original criteria of the course).
- **V2–V6**: in addition, the success criterion of [Section 1.3](#13-coordinate-system-and-success-criterion) must be met.

After a change of the demonstration strategy or the sampling range, existing data are handled according to Table 10.

**Table 10. Rules for reusing existing data**

| Situation | Action | Datasets |
|---|---|---|
| The change of strategy or acceptance criteria affects all demonstrations | Collect everything again | V2, V3, V4 |
| The strategy is unchanged and only the initial conditions are extended | Keep the existing data and add to them | V5 |
| The strategy changes only for some initial configurations | Keep the existing data, exclude the demonstrations that conflict with the new strategy, and add new ones | V6 |

Training on V5 and V6 used 298 and 366 demonstrations, respectively. In the 2 demonstrations excluded from V5, the plate was pushed during execution, so the utensils ended outside the target regions computed from the original plate position. From V6, 34 demonstrations are excluded: in 31, the fork grasp point differs from change C by more than 1 cm; the other 3 are excluded for the same reason as in V5 (they include the 2 already excluded there). The indices of the demonstrations used for training are in [v5_train_episodes.json](report/repro/v5_train_episodes.json) and [v6_train_episodes.json](report/repro/v6_train_episodes.json).

### 2.6 Data Format and Example

All datasets are stored in the LeRobot v3.0 format at 60 Hz. Each demonstration has 1,445 time steps, with the fields in Table 11. Figures 4 and 5 show one demonstration from dataset V6.

**Table 11. Dataset fields**

| Field | Dimension | Content |
|---|---|---|
| `observation.images.front`, `observation.images.wrist` | 480 × 640 × 3 | Images from the front and wrist cameras |
| `observation.state` | 9 | Arm joint angles and gripper finger positions |
| `action` | 8 | Target joint angles and gripper command |
| `object_position.fork`, `object_position.knife` | 3 | Utensil positions; used only for data verification, not as policy input |
| `lighting.rect_light` | 2 | Light intensity and color temperature; used only for data verification, not as policy input |

![Example demonstration](report/figures/demo_example_en.png)

**Figure 4. Example demonstration from dataset V6 (`episode_index` = 310).** Top: images from the front and wrist cameras at seven times. Middle: arm joint angles. Bottom: gripper opening. The vertical dashed lines mark the times of the second to sixth images. The gripper closes on the fork at 5.1 s and releases it at 11.2 s; it closes on the knife at 17.2 s and releases it at 23.3 s.

![LeRobot dataset visualizer](report/figures/visualizer.png)

**Figure 5. The demonstration of Figure 4 in the LeRobot dataset visualizer.** Images, states, and actions are continuous and complete. The demonstration can be [viewed online](https://huggingface.co/spaces/lerobot/visualize_dataset?dataset=chenpin716/cutlery-v6&episode=310).

---

## 3. Model and Training

### 3.1 ACT Architecture

The final model is ACT (Action Chunking with Transformers) [7]. From the observation at a single time step, ACT directly predicts the actions for the next 100 control steps (1.67 s). After the whole sequence has been executed, it makes the next prediction from a new observation; we do not use temporal ensembling. We use the implementation in LeRobot 0.4.4 without changes to the architecture. Figure 6 shows the architecture and Table 12 lists the settings.

![ACT architecture](report/figures/act_architecture_en.png)

**Figure 6. ACT architecture.** The dashed part is used only in training: the VAE encoder encodes the demonstrated action sequence and the joint state into a latent variable z. No demonstrated actions are available at inference, so z is set to 0.

**Table 12. ACT settings**

| Item | Setting |
|---|---|
| Image backbone | ResNet-18 [8], ImageNet-pretrained weights |
| Transformer | 4 encoder layers and 1 decoder layer; width 512, 8 attention heads, feed-forward width 3,200, dropout 0.1 |
| VAE encoder | 4 layers; 32-dimensional latent variable |
| Action sequence | Predicts 100 steps and executes 100 steps |
| Normalization | Images, states, and actions are normalized by mean and standard deviation |
| Parameters | 51.67 million |

### 3.2 Loss Function

The ACT loss is the weighted sum of the action reconstruction error and the KL divergence:

```math
\mathcal{L} = \mathcal{L}_{\mathrm{L1}} + \beta\, \mathcal{L}_{\mathrm{KL}}, \qquad \beta = 10
```

```math
\mathcal{L}_{\mathrm{L1}} = \frac{1}{BHD} \sum_{i=1}^{B} \sum_{t=1}^{H} \sum_{d=1}^{D} m_{i,t} \left| a_{i,t,d} - \hat{a}_{i,t,d} \right|
```

```math
\mathcal{L}_{\mathrm{KL}} = -\frac{1}{2B} \sum_{i=1}^{B} \sum_{j=1}^{32} \left( 1 + \log \sigma_{i,j}^2 - \mu_{i,j}^2 - \sigma_{i,j}^2 \right)
```

where *B* is the batch size, *H* = 100 is the length of the action sequence, and *D* = 8 is the action dimension; *a* and *â* are the normalized demonstrated and predicted actions; *m*<sub>*i*,*t*</sub> is 0 for padding steps beyond the end of a demonstration and 1 otherwise; *μ* and *σ*² are the mean and variance from the VAE encoder.

Diffusion Policy [9] instead predicts the noise added to the action sequence, and its loss is the mean squared error between the predicted and the actual noise. The two losses have different definitions, so their values cannot be compared directly.

### 3.3 Training Settings

Table 13 lists the training settings of the two policy models.

**Table 13. Training settings of the two policy models**

| Item | Diffusion Policy (DP-V1 to DP-V3) | ACT (ACT-V3 to ACT-V6) |
|---|---|---|
| Image backbone | ResNet-18, randomly initialized | ResNet-18, ImageNet-pretrained |
| Main network | 1D U-Net (512, 1,024, 2,048) | Transformer |
| Denoising schedule | DDPM, 100 steps | – |
| Parameters | 266.8 million | 51.67 million |
| Observation steps | 2 | 1 |
| Predicted / executed steps | 16 / 8 | 100 / 100 |
| Optimizer | Adam; weight decay 1e-6 | AdamW; weight decay 1e-4 |
| Learning rate | 1e-4; cosine decay, 500 warm-up steps | 1e-5; constant |
| Gradient clipping | 10 | 10 |
| Batch size | 8 | 16 |
| Training steps | V1: 50,000; V2: 20,000; V3: 100,000 | 80,000 |
| Training seed | 42 | 42 |

- ACT-V3 to ACT-V6 use identical training settings; only the training data differ.
- We always use the last checkpoint and never select a checkpoint by its evaluation result.
- We did not hold out a validation set. All selected demonstrations are used for training, and policy performance is measured only by evaluation in simulation.
- We did not use image augmentation in training. All lighting variation comes from random sampling in the simulator.

### 3.4 Training Loss

Figure 7 shows the training loss of each model.

![Training loss](report/figures/loss_en.png)

**Figure 7. Training loss.** (a) Diffusion Policy, moving median over 10 log points; the training log keeps only three decimal places, so the later part of the curves is stepped. (b) ACT.

The loss curves of the four ACT models almost overlap. The loss falls from about 10 to a minimum of 0.09 at about 20,000 steps, then rises slightly and stays at about 0.10. The public success rates of the four models, however, range from 84.0% to 99.0%. The final loss of DP-V1 (0.004) is also close to that of DP-V3 (0.003), while their success rates are 0% and 30%. The training loss measures only how well a model fits its own training data. It does not show whether the data cover the evaluation conditions. We therefore do not select models by training loss.

---

## 4. Results

### 4.1 Data Quality Verification

#### 4.1.1 Specification

We use the data verification tool of the course and all three axes that it supports (following the STAR-Gen taxonomy [10]). Table 14 gives the specification; the files are in [my_specs/cutlery_arrangement/](my_specs/cutlery_arrangement/).

**Table 14. Specification and rationale**

| Axis | Requirement | Rationale |
|---|---|---|
| Object position | The public ranges of the fork and the knife are each divided into 3 × 3 cells, with at least 2 demonstrations per cell | Same range as the public evaluation; a cell is 3.3 cm wide, which reveals local gaps; at least 2 per cell avoids relying on a single demonstration |
| Lighting | Intensity 2,500–8,000 and color temperature 3,000–6,500 K, divided into 3 × 3 cells, with at least 2 demonstrations per cell | Same range as the public evaluation |
| Object reference | Two kinds of wording, name and color, with at least 10 demonstrations each | The public evaluation uses both kinds |

#### 4.1.2 Verification Results

Table 15 gives the verification results of each dataset, and Figure 8 shows the coverage of V1 and V6. V6 meets all requirements except color references.

**Table 15. Verification results of the datasets**

| Item | V1 | V2 | V3 | V4 | V5 | V6 | Does V6 meet the requirement? |
|---|---:|---:|---:|---:|---:|---:|---|
| Knife position (cells met / 9) | 0 | 6 | 9 | 9 | 9 | **9** | Yes (at least 23 per cell) |
| Fork position (cells met / 9) | 0 | 9 | 9 | 9 | 9 | **9** | Yes (at least 30 per cell) |
| Lighting (cells met / 9) | 2 | 9 | 9 | 9 | 9 | **9** | Yes (at least 37 per cell) |
| Name references (demonstrations) | 99 | 99 | 199 | 197 | 294 | **393** | Yes |
| Color references (demonstrations) | 1 | 1 | 1 | 3 | 6 | **7** | **No** (10 required) |

The requirement for color references is not met. Neither policy model in this work takes text as input, so this does not affect the evaluation results reported here. A language-conditioned model would need more demonstrations of this kind.

![Coverage of V1 and V6](report/figures/coverage_en.png)

**Figure 8. Coverage reported by the verification tool of the course.** Green cells meet the requirement; pink cells do not. (a)–(c): V1. (d)–(f): V6.

#### 4.1.3 Success Inside and Outside the Public Range

With the `compare` function of the course tool, we divided the 50 trials of the extended-range evaluation by whether both utensils start in the public range (Table 16). The last column is the result of a separate specification for the extended range ([report/wide_spec/](report/wide_spec/)), which divides the knife positions into 5 × 4 cells.

**Table 16. Extended-range evaluation: successes inside and outside the public range**

| Model | Inside | Outside | Total | Extended-range coverage of the training data (knife, cells met / 20) |
|---|---:|---:|---:|---:|
| ACT-V4 | 5/6 | 11/44 (25.0%) | 16/50 | 4 |
| ACT-V5 | 6/6 | 41/44 (93.2%) | 47/50 | 19 |
| ACT-V6 | 6/6 | 43/44 (97.7%) | 49/50 | 20 |

Dataset V4 fully meets the position and lighting requirements for the public range, yet ACT-V4 succeeds in only 25.0% of the trials outside it. Meeting a specification therefore supports only the range that the specification covers. It does not extend to other initial conditions.

#### 4.1.4 Sufficiency of the Data

For the public evaluation, the data are sufficient for the task: V6 meets the position and lighting requirements, and ACT-V6 succeeds in 98.7% of the trials. The verification tool, however, checks the position of each utensil separately and cannot detect gaps in the **relative position** of the two utensils. V5 meets the requirement in every position cell, but all 5 public failures of ACT-V5 fall into one type of relative configuration. This result led to the design of dataset V6 ([Section 4.6](#46-close-range-configurations-failure-analysis-and-improvement)).

### 4.2 Public Evaluation

Figure 9 shows the public success rate of each model. Table 17 summarizes the diagnosis and change behind each version, and Table 18 gives the results of ACT-V5 and ACT-V6 for each evaluation seed.

![Public success rate of each model](report/figures/progress_en.png)

**Figure 9. Public success rate of each model.** The error bars are 95% Wilson intervals. The horizontal axis gives the number of successes and trials.

**Table 17. Diagnosis, change, and public evaluation result of each version**

| Model | Diagnosis of the previous version | Change in this version | Successes / trials | Success rate | 95% confidence interval |
|---|---|---|---:|---:|---:|
| DP-V1 | – | Course default settings (baseline) | 0/50 | 0% | 0–7.1% |
| DP-V2 | V1 has 0 demonstrations with both utensils in the public range | Wider sampling of positions and lighting | 0/50 | 0% | 0–7.1% |
| DP-V3 | The state machine fails at far positions, so V2 has no knife positions with y > 25.4 cm | Change A; more demonstrations in the public range | 15/50 | 30.0% | 19.1–43.8% |
| ACT-V3 | In 30 of the 35 failures, the fork is not lifted | Policy model changed to ACT, same data | 84/100 | 84.0% | 75.6–89.9% |
| ACT-V4 | When the knife lies on the fork, the failure rate is 47.6% | Change B; all data collected in the public range | 99/100 | 99.0% | 94.6–99.8% |
| ACT-V5 | Only 16/50 successes in the extended-range evaluation | 100 more demonstrations from the extended range | 295/300 | 98.3% | 96.2–99.3% |
| **ACT-V6** | All 5 failures are close-range configurations | Change C; 100 more close-range demonstrations | **296/300** | **98.7%** | **96.6–99.5%** |

**Table 18. Successes of ACT-V5 and ACT-V6 for each evaluation seed (50 trials per seed)**

| Model | 42 | 43 | 44 | 45 | 46 | 47 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACT-V5 | 49 | 49 | 49 | 48 | 50 | 50 | 295/300 |
| ACT-V6 | 49 | 49 | 49 | 50 | 50 | 49 | **296/300** |

- The number of trials differs between models. Comparisons between models should therefore rely on the paired tests on identical initial conditions (Tables 19, 22, and 25).
- ACT-V5 succeeds in 197/200 trials on seeds 44–47 (98.5%, 95% confidence interval 95.7–99.5%). These 200 trials played no part in the development of ACT-V5 and are the only independent test in this work.
- None of the pairwise differences between ACT-V4, ACT-V5, and ACT-V6 on the public evaluation is significant (p = 1.00). V5 improves performance outside the public range ([Section 4.5](#45-effect-of-the-extended-range-data)), and V6 targets a specific failure configuration ([Section 4.6](#46-close-range-configurations-failure-analysis-and-improvement)).

### 4.3 Comparison of the Policy Models

DP-V3 and ACT-V3 use the same training data. They are compared on the 50 identical initial conditions of seed 42.

**Table 19. Paired comparison of DP-V3 and ACT-V3 (seed 42, 50 trials)**

| Model | Success | Knife lifted | Fork lifted |
|---|---:|---:|---:|
| DP-V3 | 15 | 41 | 20 |
| ACT-V3 | **45** | 49 | 50 |

31 trials changed from failure to success and 1 from success to failure (p = 1.5 × 10⁻⁸). The main cause of failure of DP-V3 is grasping: of its 35 failures, only the fork is not lifted in 21, and neither utensil is lifted in 9. Dataset V3 already covers all position cells of the public range (Table 15), and the same data are enough for ACT to succeed in 45 trials. The low success rate of DP-V3 is therefore not caused by insufficient data coverage alone.

The two models differ in network architecture, backbone pretraining, training steps, batch size, and action sequence length, and we did not tune the hyperparameters of Diffusion Policy. This comparison therefore shows only that ACT performs better under our settings. **The difference cannot be attributed to a single factor.**

### 4.4 Effect of the Changes to the Demonstration Strategy

This section covers changes A and B. All comparisons of the state machine use the same start positions before and after the change.

#### 4.4.1 Change A: Fixed Lift Target

V2 samples knife positions with y from 10 to 30 cm, but the largest value among the saved demonstrations is only 25.4 cm. The state machine often fails at far positions, and failed demonstrations are not saved. A weakness of the demonstration strategy thus becomes a gap in the data. In this situation, collecting more demonstrations does not fill the region effectively; the strategy must be corrected first. Table 20 shows the effect of change A.

**Table 20. State-machine successes before and after change A (100 start positions in the public range)**

| Knife start | Before | After | Failure→success | Success→failure | p |
|---|---:|---:|---:|---:|---:|
| Nearer 50 (y < 25 cm) | 44/50 | 40/50 | 3 | 7 | 0.34 |
| Farther 50 (y > 25 cm) | 3/50 | **45/50** | 43 | 1 | 5.1 × 10⁻¹² |
| Total | 47/100 | **85/100** | 46 | 8 | 1.4 × 10⁻⁷ |

Success at the far positions improves greatly, and the change at the near positions is not significant. We therefore adopted change A.

#### 4.4.2 Change B: Pick Order

The placement point of the knife (x = 10 cm) is next to the public start range of the fork (x 0 to 10 cm). A knife that is placed first can come to rest on the fork that has not yet been moved, and is then carried out of its target region when the fork is picked up (Figure 10).

![Overlap of the fork start and the knife placement](report/figures/pick_order_en.png)

**Figure 10. Overlap of the fork start position and the knife placement position (top view).** Example from a failed trial of ACT-V3 in the public evaluation (seed 42, `episode` = 20). Solid shapes: start positions. Translucent shapes: placement positions of the state machine. The outlines are taken from the 3D models of the utensils.

The public evaluation of ACT-V3 supports this explanation. We count the knife as resting on the fork if it is at least 6 mm above its initial height at 13 s. Of the 21 trials in which this is the case, 10 fail (47.6%); of the other 79 trials, only 6 fail (7.6%); Fisher exact test, p = 7.9 × 10⁻⁵. Table 21 shows the effect of the pick order on the state machine.

**Table 21. Effect of the pick order on the state machine (400 start positions in the public range)**

| Start positions | Knife first | Fork first | Failure→success | Success→failure | p |
|---|---:|---:|---:|---:|---:|
| All | 347/400 | **374/400** | 42 | 15 | 4.6 × 10⁻⁴ |
| Fork at x ≥ 8 cm and y < 14.5 cm | 4/28 | **28/28** | 24 | 0 | 1.2 × 10⁻⁷ |

We also tested an alternative: keep the original order and move the placement point of the knife outward to avoid the fork. On 100 identical start positions, moving the placement point from 10 cm to 13 cm and 14 cm reduced the successes of the state machine from 85 to 75 and 51. We therefore rejected it.

With change B, ACT-V4 succeeds in 99 of the same 100 trials, against 84 for ACT-V3 (failure→success 15, success→failure 0, p = 6.1 × 10⁻⁵). V4 also concentrates the collection on the public range, however, so **this gain cannot be attributed entirely to the pick order**.

### 4.5 Effect of the Extended-Range Data

ACT-V4 already reaches 99.0% on the public evaluation. A hidden evaluation may contain other initial conditions, so we tested generalization with the extended-range evaluation. ACT-V4 succeeds in only 16/50 trials. It succeeds in 10 of the 11 trials in which the knife starts in the public range, but in only 6 of the 39 trials in which it starts outside. In 32 of the 34 failures, the knife is not lifted, and in all of these 32 trials it starts outside the public range (Figure 11a).

![Knife start positions and outcomes in the extended-range evaluation](report/figures/extended_range_en.png)

**Figure 11. Knife start position and outcome of each trial in the extended-range evaluation.** Gray points are the knife start positions in the training demonstrations of the model; the black frame is the public range. The three models face the same 50 initial conditions.

For V5, we therefore kept the demonstration strategy unchanged and added 100 demonstrations from the extended range (98 of them used for training).

**Table 22. Effect of the extended-range demonstrations (identical initial conditions)**

| Evaluation | ACT-V4 | ACT-V5 | Failure→success | Success→failure | p |
|---|---:|---:|---:|---:|---:|
| Extended-range, 50 trials | 16 | **47** | 31 | 0 | 9.3 × 10⁻¹⁰ |
| Public, 100 trials (seeds 42, 43) | 99 | 98 | 1 | 2 | 1.00 |

Success in the extended range improves significantly. No significant change is observed on the public evaluation.

### 4.6 Close-Range Configurations: Failure Analysis and Improvement

#### 4.6.1 Failure Analysis

In all 5 public failures of ACT-V5, the fork is not lifted and the knife starts immediately to the left of the fork (displacement from the knife to the fork: Δx 3.3 to 6.0 cm, Δy −9.2 to −7.8 cm). In a region defined by Δx 3.3 to 6.5 cm and Δy −9.5 to −5 cm, 5 of 16 trials fail; outside this region, all 284 trials succeed (Figure 12a). We defined this region after seeing the failures. It is therefore only a hypothesis, which we test separately with the close-range evaluation.

![Displacement from the knife to the fork and outcome](report/figures/close_configuration_en.png)

**Figure 12. Initial displacement from the knife to the fork and outcome of the 300 public trials.** The black frame is the region defined from the failures of ACT-V5.

- **Gripper height**: when the gripper first closes, the midpoint between the fingers is a median of 5.79 cm above the origin of the fork in the successful trials (≥ 6.3 cm in only 4 of 295) and 6.33–6.74 cm in the 5 failures. This suggests that the left finger touches the knife handle and keeps the gripper too high to grasp the fork. This inference rests only on position records. We have no direct evidence from contact forces or images.
- **Demonstration strategy**: on 400 close-range start positions in the public range (the same as in Table 24), the original state machine succeeds in only 57 of 125 attempts inside this region (45.6%), against 252 of 275 outside it (91.6%). The demonstration strategy itself is unreliable in this configuration.
- **Share of the data**: failed demonstrations are not saved, so this region makes up only 2/200 demonstrations of V4 (1.0%) and 3/298 of the V5 training data (1.0%). This is below its share of the public evaluation (16/300 trials, 5.3%).

We therefore first changed the demonstration strategy (change C) and then added demonstrations of this configuration.

#### 4.6.2 Choice of the Grasp-Point Shift

We compared seven shifts on 200 close-range start positions (Table 23).

**Table 23. Additional shift of the grasp point and state-machine successes (200 close-range start positions)**

| Additional shift (cm) | 0 (original) | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Successes | 146 | 197 | **198** | 197 | 191 | 179 | 175 |

The results for 3–5 cm are similar, so we chose the middle value, 4 cm. We then confirmed the effect of change C on start positions that had not been used for the choice (Table 24).

**Table 24. State-machine successes before and after change C (400 start positions per configuration)**

| Initial configuration | Before | After | Failure→success | Success→failure | p |
|---|---:|---:|---:|---:|---:|
| Public range, close-range | 309 | **389** | 90 | 10 | 3.1 × 10⁻¹⁷ |
| Extended range, close-range | 315 | **388** | 80 | 7 | 8.3 × 10⁻¹⁷ |
| Public range, random | 377 | 390 | 18 | 5 | 0.011 |
| Extended range, random | 363 | 364 | 5 | 4 | 1.00 |

Change C improves success in close-range configurations and does not reduce it in random configurations. In the region defined in Section 4.6.1, the successes of the state machine rise from 57/125 (45.6%) to 122/125 (97.6%). With the added demonstrations, the share of this region in the training data rises from 1.0% to 5.7% (21/366).

#### 4.6.3 Policy Results

We fixed the acceptance rule before training: no clear decline on the public and extended-range evaluations, and an improvement on the close-range evaluation.

**Table 25. Paired comparison of ACT-V5 and ACT-V6 (identical initial conditions)**

| Evaluation | ACT-V5 | ACT-V6 | Failure→success | Success→failure | p |
|---|---:|---:|---:|---:|---:|
| Public, 300 trials | 295 | 296 | 5 | 4 | 1.00 |
| Extended-range, 50 trials | 47 | 49 | 2 | 0 | 0.50 |
| Close-range, 50 trials | 44 | **49** | 6 | 1 | 0.125 |

All three conditions are met, so ACT-V6 is the final model.

1. ACT-V6 succeeds in all 5 public trials that ACT-V5 failed because the fork was not lifted. In the region of Figure 12, successes rise from 11/16 to 16/16.
2. The overall public success rates do not differ significantly.
3. The improvement on the close-range evaluation is not statistically significant (p = 0.125). With only 50 trials, random variation cannot be excluded.

### 4.7 Summary of Failure Modes

#### 4.7.1 Classification of the Failures

Table 26 classifies the failures of each model by whether the utensils were lifted.

**Table 26. Classification of the failures of each model**

| Model | Evaluation | Failures / trials | Only the knife not lifted | Only the fork not lifted | Neither lifted | Both lifted, not completed |
|---|---|---:|---:|---:|---:|---:|
| DP-V2 | Public | 50/50 | 0 | 5 | 44 | 1 |
| DP-V3 | Public | 35/50 | 0 | 21 | 9 | 5 |
| ACT-V3 | Public | 16/100 | 1 | 0 | 0 | 15 |
| ACT-V4 | Public | 1/100 | 0 | 0 | 0 | 1 |
| ACT-V4 | Extended-range | 34/50 | 29 | 1 | 3 | 1 |
| ACT-V5 | Public | 5/300 | 0 | 5 | 0 | 0 |
| ACT-V5 | Extended-range | 3/50 | 1 | 0 | 1 | 1 |
| ACT-V5 | Close-range | 6/50 | 0 | 4 | 1 | 1 |
| ACT-V6 | Public | 4/300 | 1 | 0 | 0 | 3 |
| ACT-V6 | Extended-range | 1/50 | 0 | 0 | 0 | 1 |
| ACT-V6 | Close-range | 1/50 | 0 | 1 | 0 | 0 |

DP-V1 is not included because its evaluation did not record trajectories.

#### 4.7.2 Remaining Failures of ACT-V6

The 4 public failures of ACT-V6 fall into two groups. We formed these groups after seeing the failures, so this is a post hoc analysis.

**(1) The plate is pushed (3 trials).** The plate moves 17.8, 10.8, and 7.7 cm (seeds 42, 43, and 44). In the trials of seeds 42 and 44, both utensils are placed inside the target regions computed from the original plate position, and the trials fail only because the plate moved. In the trial of seed 43, the knife is also not lifted. The position records show the following:

- **Initial contact between the fork and the plate**: in 87 of the 300 public trials, the end of the fork handle already rests on the plate rim at the start (the fork is at x 0 to 4 cm and y 10 to 17.4 cm; we identify these trials by the resting height of the fork, which is more than 0.2 cm above that of a fork lying flat on the table). All 3 failures belong to this group. In the other 213 trials, the plate never moves more than 3 cm (Fisher exact test, p = 0.024). The 3 demonstrations excluded from the training data because the plate was pushed also have fork start positions in this range.
- **Timing**: the plate always begins to move 0.15–0.20 s after the gripper first closes.
- **Lateral offset**: in the trials of seeds 43 and 44, the midpoint between the fingers is 3.0 cm to the right of the fork when the gripper first closes, and the fork has already been pushed 5.1 and 2.7 cm before that. In the other 298 trials, the fork moves at most 0.6 cm before the gripper closes.

This suggests that the closing force of the gripper reaches the plate through the fork that touches the plate rim. We have no direct evidence from contact forces. Initial contact is also not a sufficient condition: in the same 87 trials, ACT-V5 never moves the plate more than 3 cm (maximum 2.4 cm).

**(2) The fork shifts while falling (1 trial, seed 47).** The fork is released 7.7 cm above its final height, moves 3.4 cm to the right during the fall, and stops 0.3 cm outside its target region. This is related to the release height in the demonstrations ([Section 2.4.1](#241-motion-sequence)).

Figure 13 compares the lateral offset of the two models on the same 300 initial conditions. The number of trials with an offset above 1.5 cm rises from 1 for ACT-V5 to 10 for ACT-V6 (9 only for ACT-V6, 0 only for ACT-V5; McNemar test, p = 0.0039). In 7 of these trials the fork starts at x < 1 cm, near the left limit (x = 0) of the fork sampling range of V2–V6. This is a side effect of V6. Each setting was trained only once, so **we cannot tell whether it comes from the change of data or from the randomness of training**.

![Lateral offset when the gripper first closes](report/figures/lateral_offset_en.png)

**Figure 13. Lateral offset when the gripper first closes in the public evaluation.** The vertical axis is the x coordinate of the midpoint between the fingers minus the initial x coordinate of the fork. The gray band is ±1.5 cm.

Pushing the plate is not unique to ACT-V6. Among all 1,150 trials with recorded trajectories, the plate moves more than 3 cm in 7. Besides the 3 trials of ACT-V6, these are 1 trial each of DP-V3 and ACT-V3 in the public evaluation and 2 trials of ACT-V4 in the extended-range evaluation. In 6 of the 7 trials, the fork rests on the plate rim at the start.

### 4.8 Policy Execution

Figure 14 shows ACT-V6 during the public evaluation.

![ACT-V6 during the public evaluation](report/figures/rollout1_en.png)

**Figure 14. ACT-V6 during the public evaluation (seed 42, `episode` = 0).** The images come from an additional close-up camera and are for illustration only; they are not policy input. (h) is the moment at which the trial is judged successful; the gripper still holds the knife.

Figure 15 is a continuous recording of the same trial from a separate run.

![Continuous recording of ACT-V6](report/figures/rollout.webp)

**Figure 15. Continuous recording of ACT-V6 (seed 42, `episode` = 0).** Original speed, uncut.

Full-resolution recordings (select "View raw" to download): [seed 42, `episode` = 0](report/videos/trial1.mp4), [seed 42, `episode` = 4](report/videos/trial5.mp4).

### 4.9 Timeline

Table 27 gives the timeline of each stage.

**Table 27. Timeline of data collection, training, and evaluation (December 2026)**

| Date | Data collection | Training | Public evaluation |
|---|---|---|---:|
| 21–22 | V1: 100 demonstrations, 2.0 h | DP-V1: 50,000 steps, 2.5 h | 0/50 |
| 22 | V2: 100 demonstrations, 2.7 h | DP-V2: 20,000 steps, 1.0 h | 0/50 |
| 22–23 | V3: 200 demonstrations, 4.6 h | DP-V3: 100,000 steps, 4.8 h | 15/50 |
| 24 | – (reuses V3) | ACT-V3: 80,000 steps, 3.6 h | 84/100 |
| 24–25 | V4: 200 demonstrations, 4.0 h | ACT-V4: 80,000 steps, 3.6 h | 99/100 |
| 25 | V5: 100 new demonstrations, 2.1 h | ACT-V5: 80,000 steps, 3.6 h | 295/300 |
| 25 | V6: 100 new demonstrations, 2.0 h | ACT-V6: 80,000 steps, 3.6 h | 296/300 |

---

## 5. Discussion

### 5.1 Main Findings

1. **The demonstrations must cover the initial conditions of the evaluation.** ACT-V4 succeeds in 10/11 trials with the knife in the public range and in only 6/39 trials with the knife outside it. After 98 demonstrations from the extended range were added, success in the extended-range evaluation rose from 16/50 to 47/50. We did not train a control with the same number of additional demonstrations from the public range, so we cannot separate the contribution of the added positions from that of the added quantity.
2. **Failures of the demonstration strategy create gaps in the data.** Failed demonstrations are not saved, so regions in which the state machine often fails are also sparse in the data. The far knife positions in V2 and the close-range configurations in V5 are two examples: before the strategy was changed, the state machine succeeded in 3/50 and 57/125 attempts. After the changes, it succeeded in 45/50 and 122/125 attempts on the same start positions, which made further collection efficient.
3. **High success on the public evaluation does not imply generalization.** ACT-V4 reaches 99.0% on the public evaluation but only 32.0% on the extended-range evaluation.
4. **A specification that checks each object separately cannot detect gaps in the relative position of objects.** V5 fully meets the position requirements, yet its public failures are concentrated in one type of relative configuration.
5. **After one failure mode is fixed, all evaluations must be repeated on the same initial conditions.** ACT-V6 resolves the 5 public failures of ACT-V5, but 4 trials that had succeeded now fail, and the lateral offset of the gripper increases (Figure 13).
6. **The training loss does not predict task success.** The final loss of all four ACT models is about 0.10, while their public success rates range from 84.0% to 99.0%.

### 5.2 Limitations

1. **The success criterion does not cover the state after release.** The evaluation stops a trial when the condition first becomes true. In all 774 successful public trials of the ACT models, the gripper command is "closed" at that moment, which means that the gripper still holds the knife. The success rates in this document are therefore not the rates at which the knife stays in its target region after release. The acceptance criteria for demonstrations are checked after release and do not have this limitation.
2. **The public evaluation is not fully independent of development.** Seeds 42 and 43 were used to compare versions, and the failures on seeds 44–47 were used to design V6. The public success rate of ACT-V6 may therefore be higher than its success rate on a hidden evaluation.
3. **The randomness of training is not quantified.** Each setting was trained once with a single training seed. The confidence intervals do not include the variation between training runs.
4. **Simulation and inference are not fully deterministic.** In the official evaluation of ACT-V6 on seed 42, the second trial (`episode` = 1) fails. In 5 repeated runs from the same initial conditions, this trial succeeds 4 times and fails once. Differences of 1–2 trials are therefore not meaningful.
5. **Some comparisons are confounded.** The comparison of Diffusion Policy and ACT changes several settings at once (Section 4.3); V4 changes both the pick order and the sampling range (Section 4.4.2); V6 both adds new demonstrations and excludes some existing ones (Section 2.5).
6. **Our own evaluations are small.** The extended-range and close-range evaluations each have only 50 trials with a single seed, and we designed them ourselves.
7. **Some analyses are post hoc.** We defined the region in Section 4.6.1 and the groups in Section 4.7.2 after seeing the failures. The former was tested with the separate close-range evaluation; the latter have not yet been tested on new initial conditions.
8. **Results are from simulation only.** We did not test on a physical robot.

### 5.3 Future Work

- Add a check after the gripper opens, to measure how often the knife stays in its target region after release.
- Lengthen phase 6 of the state machine so that the utensils are released near the table, to reduce displacement during the fall.
- Extend the sampling range of the fork to x < 0, so that the left limit of the public range lies inside the training data, and test whether the lateral offset and the plate displacement decrease; also record contact forces to test the inference in Section 4.7.2.
- Train each setting with at least 3 seeds, to separate the effect of the data from the randomness of training.
- Extend the verification tool to check the coverage of the relative position of the two utensils directly.
- Add demonstrations with color references and evaluate a language-conditioned policy.

---

## 6. Work Distribution

- **林煒倫:** Led the advanced tableware sorting work, including system development, evaluation, and analysis of results.
- **陳品瑄:** Implemented the cutlery arrangement code, trained the policies, and compared model performance.
- **黃承毅:** Collected and organized cutlery arrangement demonstrations and prepared the training dataset.
- **呂宥憲:** Developed the presentation, visualized the project results, and produced the demonstration videos.

## 7. Public Resources

The datasets and the final model are public on Hugging Face (Table 28). Tables 29 and 30 list the course code that we modified and the external sources that we used.

**Table 28. Datasets and model (Hugging Face)**

| Name | Type | Demonstrations | Description |
|---|---|---:|---|
| [`act-cutlery-v6`](https://huggingface.co/chenpin716/act-cutlery-v6) | Model | – | Final model ACT-V6, step 80,000 |
| [`cutlery-v6`](https://huggingface.co/datasets/chenpin716/cutlery-v6) | Dataset | 400 | V6; its first 200 and first 300 demonstrations are V4 and V5 |
| [`cutlery-v3`](https://huggingface.co/datasets/chenpin716/cutlery-v3) | Dataset | 200 | V3 |
| [`cutlery-v2`](https://huggingface.co/datasets/chenpin716/cutlery-v2) | Dataset | 100 | V2 |
| [`cutlery-v1`](https://huggingface.co/datasets/chenpin716/cutlery-v1) | Dataset | 100 | V1 |

**Table 29. Modified course code**

| File | Change |
|---|---|
| [cutlery_arrangement.py](packages/simulator/src/simulator/datagen/state_machine/cutlery_arrangement.py) | Changes A, B, and C to the demonstration strategy |
| [cutlery_arrangement_env_cfg.py](packages/simulator/src/simulator/tasks/cutlery_arrangement/cutlery_arrangement_env_cfg.py) | Collection settings for the public range, the extended range, and close-range configurations |
| [domain_randomization.py](packages/simulator/src/simulator/utils/domain_randomization.py) | Limits on the relative displacement of two objects during sampling |
| [generate.py](scripts/datagen/generate.py) | Options for the collection setting and the target count; the task success criterion added to the acceptance criteria |
| [rollout.py](scripts/rollout.py) | Option to record gripper and utensil trajectories; does not affect the execution or the judgment of the evaluation |
| [store.py](scripts/store.py) | Fix of the number format when verification results are written as JSON |

**Table 30. External sources**

| Source | Used for |
|---|---|
| [Course framework](https://github.com/HCIS-Lab/physical-ai26-course-project) | Task, scene, state-machine template, data verification tool, and evaluation file |
| [Isaac Sim](https://developer.nvidia.com/isaac/sim) [3], [Isaac Lab](https://github.com/isaac-sim/IsaacLab) [4], [LeIsaac](https://github.com/LightwheelAI/leisaac) [5] | Physics simulation, rendering, and task environment |
| [LeRobot](https://github.com/huggingface/lerobot) [6] | Dataset format, training code, and implementations of ACT and Diffusion Policy |

No external robot demonstration data were used.

## References

1. E. B. Wilson. "Probable inference, the law of succession, and statistical inference." *Journal of the American Statistical Association*, 22(158):209–212, 1927.
2. Q. McNemar. "Note on the sampling error of the difference between correlated proportions or percentages." *Psychometrika*, 12(2):153–157, 1947.
3. NVIDIA Corporation. *NVIDIA Isaac Sim: Robotics simulation and synthetic data generation.* https://developer.nvidia.com/isaac/sim
4. M. Mittal et al. "Isaac Lab: A GPU-accelerated simulation framework for multi-modal robot learning." arXiv:2511.04831, 2025.
5. LightwheelAI. *LeIsaac.* https://github.com/LightwheelAI/leisaac
6. R. Cadene et al. *LeRobot: State-of-the-art machine learning for real-world robotics in PyTorch.* https://github.com/huggingface/lerobot, 2024.
7. T. Z. Zhao, V. Kumar, S. Levine, and C. Finn. "Learning fine-grained bimanual manipulation with low-cost hardware." *Robotics: Science and Systems (RSS)*, 2023. arXiv:2304.13705.
8. K. He, X. Zhang, S. Ren, and J. Sun. "Deep residual learning for image recognition." *CVPR*, 2016, pp. 770–778.
9. C. Chi, Z. Xu, S. Feng, E. Cousineau, Y. Du, B. Burchfiel, R. Tedrake, and S. Song. "Diffusion Policy: Visuomotor policy learning via action diffusion." *Robotics: Science and Systems (RSS)*, 2023. arXiv:2303.04137.
10. J. Gao, S. Belkhale, S. Dasari, A. Balakrishna, D. Shah, and D. Sadigh. "A taxonomy for evaluating generalist robot manipulation policies." *IEEE Robotics and Automation Letters*, 2026. arXiv:2503.01238.
