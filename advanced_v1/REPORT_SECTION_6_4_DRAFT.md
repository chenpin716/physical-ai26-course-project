# Advanced Level (V1) — Section 6.4 English Report Draft (Architecture & Experimental Setup)

This document provides concise, copy-paste-ready **English** sections aligned with **Section 6.4 (Report Format)** of the course project specification (*Course Project: Robot Learning from Evaluation Feedback*). It documents the task motivation, high-level system architecture, data collection and training protocol, extended RDF/SHACL data verification, quantitative/qualitative results, and error analysis, paired with complete reproducible source code in [`advanced_v1/`](README.md), the public LeRobot v3.0 dataset [`wei0516/adv45-v1-p2-recap300`](https://huggingface.co/datasets/wei0516/adv45-v1-p2-recap300), and the public fine-tuned Pi0.5 checkpoint [`wei0516/adv45-v1-p2-recap300-pi05-22k`](https://huggingface.co/wei0516/adv45-v1-p2-recap300-pi05-22k).

---

## 1. Task Description (Advanced Level)

### Motivation
While the Entry Level tasks involve short-horizon manipulation of 2–3 isolated objects in open tabletop space, realistic domestic and food-service tabletop clearing requires **long-horizon sequential manipulation** under dense clutter, partial occlusion, vertical stacking, and multi-destination sorting constraints. To bridge this gap, we formulate an original **Multi-Object Tableware Sorting and Stacking** task in Isaac Sim / Isaac Lab using the same single-arm Franka Panda embodiment.

### Task Formulation & Success Criteria
- **Scene & Objects:** Each table spawns **2 to 16 tableware items** (0–4 each of black bowls, gray bowls, orange cups, and white cups) within the front-reachable tabletop workspace, including mixed-color bowl stacks up to 4 layers high and randomized scene lighting (intensity and color temperature).
- **Sorting & Stacking Goals:**
  - **Green basket (bowls):** Sort black and gray bowls into separate color-matched slots, stacking same-color bowls upright up to 4 layers high with aligned rims and stable bases.
  - **Red basket (cups):** Place orange and white cups upright onto the red basket floor in separate color-matched rows without stacking.
- **Strict Pure-RGB Closed-Loop Contract:** During evaluation, perception, planning, and control rely **exclusively on RGB camera observations (elevated front camera + wrist camera) and robot joint proprioception**. No simulator ground-truth object poses or states are ever accessed during rollout.
- **Official Evaluation Criteria:** After an episode terminates, an independent official scorer evaluates every object against geometric, uprightness, floor-contact, stack-alignment, stability (low velocity), and zero wrong-basket criteria. A table achieves **Full Clear (`full_success`)** only if **100% of spawned objects** pass all checks with zero wrong-basket placements.

---

## 2. System Architecture & Data Collection Improvements (Advanced vs. Entry)

### High-Level Closed-Loop Architecture
To scale a visuomotor Vision-Language-Action (VLA) policy from 2–3 isolated objects to 16 cluttered, stacked objects without simulator ground-truth access, we adopt a **two-loop decoupled architecture** that separates **global scene reasoning** (outer loop, Stages 1–2, executed once per transfer) from **contact-rich visuomotor control** (inner loop, Stages 3–5, executed continuously by Pi0.5):

![System Architecture](figures/system_architecture.png)

- **Input Contract (Pure-RGB & Proprioception Only):** Elevated front RGB (`480×640`), wrist RGB (`480×640`), and 9-DoF robot joint/finger measurements. No simulator object poses are read during evaluation.
- **Stage 1 — Pure-RGB Perception & Cross-Transfer Scene Memory:** Estimates visible cups, 1–4 layer mixed-color bowl stacks, colors, and tilted rims solely from front RGB, while maintaining persistent tabletop column and bowl-color memory across sequential transfers and pick retries to prevent unstacking occlusion misses and transient color flips.
- **Stage 2 — Risk-Aware Dependency & Task Planning:** Models spatial blocking, tall-stack transit risk, and vertical stacking dependencies via dynamic programming to choose a safe unstacking/clearance order, an unobstructed grasp approach direction, and spaced destination basket slots (green basket: same-color bowl stacks up to 4 high; red basket: non-stacking upright cup rows spaced to prevent neighbor knock-over).
- **Stage 3 — Target-Conditioned Dual-View Prompting & Goal Conditioning:** Disambiguates the single active target among up to 16 visually identical items by projecting compact visual target cues onto both front and wrist views, paired with a drift-free, train–eval-consistent pure-RGB goal-relative offset and five fixed atomic sub-task instructions (`Pick/Place/Stack the bowl.`, `Pick/Place the cup.`).
- **Stage 4 — Full-Parameter Pi0.5 VLA Policy (End-to-End Motion Execution):** A full-parameter fine-tuned Pi0.5 policy (adapted with targeted corrective demonstrations and recovery-weighted post-training) predicts 50-step action chunks directly in native 8-DoF absolute joint space (7 arm joint targets + gripper), executing every physical manipulation phase end-to-end (approach, grasp, lift, carry, place/stack, and basket withdrawal).
- **Stage 5 — Kinematic Safety Guard & Closed-Loop Recovery:** Enforces joint limits, per-step motion bounds, and table/self-collision checks; aligns release execution cadence to eliminate release timeouts, retries or defers stalled picks, verifies clean basket withdrawal, and loops back to Stage 1 to re-observe the tabletop until cleared.

### Atomic Sub-Task Decomposition & Online Causal Instruction Switching
Conditioning a VLA on a single monolithic instruction (e.g., *"sort all 16 bowls and cups"*) forces the policy to implicitly track global ordering and counts across long horizons, which degrades reliability as clutter scales. Inspired by subgoal-aware manipulation (**SADP**) and hierarchical subtask conditioning in **$\pi_{0.5}$**, we decompose every object transfer into a **two-step atomic command pair** drawn from a fixed **5-command vocabulary**:

| Transfer Type | Atomic Pick Instruction | Causal Switch Trigger | Atomic Place / Stack Instruction |
|---|---|---|---|
| Base-layer bowl | `Pick the bowl.` | Confirmed grasp hold & tabletop lift | `Place the bowl.` |
| Stacked bowl (layers 2–4) | `Pick the bowl.` | Confirmed grasp hold & tabletop lift | `Stack the bowl.` |
| Upright cup | `Pick the cup.` | Confirmed grasp hold & tabletop lift | `Place the cup.` |

- **Causal (Non-Fixed-Step) Switching:** Transitions never rely on open-loop step counts. During `Pick`, the controller monitors causal proprioceptive grip-hold and lift-readiness signals. Once a stable lift is confirmed, the active language instruction atomically switches to `Place` or `Stack`, the visual target cue updates from the tabletop object to the destination basket slot, and the action-chunk buffer is flushed so the next sub-task begins immediately without stale pick trajectories.
- **Direct Transfer Chaining & Fault Recovery:** After release and verified basket withdrawal, the outer loop re-scans the tabletop and issues the next `Pick` instruction directly from above the basket (avoiding redundant resets to `HOME`). If a pick stalls or yields an empty grip prior to switching, the controller safely retreats open-gripper, retries or defers the item, and re-plans.

### Key Design Improvements over Entry Level
1. **Action Representation & Full-Model Adaptation:** Instead of relying solely on short-horizon single-instruction imitation, all manipulation motions (grasping, unstacking, carrying, placing, stacking, and basket withdrawal) are executed end-to-end by a full-parameter fine-tuned **Pi0.5** VLA policy operating directly in **native 8-DoF joint-position space** (7 arm joints + gripper), avoiding inverse-kinematics singularities in dense clutter.
2. **Task Decomposition via Fixed Sub-Task Vocabulary:** Long-horizon 16-object sorting is decomposed into five atomic language-conditioned skills (`Pick the bowl.`, `Place the bowl.`, `Stack the bowl.`, `Pick the cup.`, `Place the cup.`), enabling compositional generalization across arbitrary object counts (1–16) and stack heights (1–4).
3. **Pure-RGB Target Conditioning & Scene Persistence:** Visual target conditioning disambiguates the active target among up to 16 visually identical objects across both front and wrist viewpoints, while cross-transfer scene memory mitigates transient occlusions when unstacking mixed-color bowl columns.
4. **Targeted Recovery & Clutter-Aware Demonstration Collection:** Compared to the Entry Level scripted state machine, Advanced Level data collection uses an automated motion-planned expert across dense multi-object scenes (1–16 items, randomized lighting and stack topologies), augmented with recovery demonstrations covering diverse grasp approaches and imperfect basket layouts.

---

## 3. Data Collection & Policy Training Overview

### Demonstration Data Collection (Episode Counts & Proportions)
All Advanced Level demonstrations were collected in Isaac Sim (`30 fps`, dual `480×640` front + wrist RGB and 8-DoF joint actions) using **100% automated motion-planned expert and scripted perturbation/recovery rollouts** (**0% human teleoperation**), ensuring exact geometric precision across 1–16 cluttered objects and 1–4 layer mixed-color bowl stacks. Across the 4-stage progressive curriculum, we collected **500 unique episodes** in total:

| Collection Batch / Stage | Collection Method | Unique Episodes | Share of Total | Dataset Used in Stage (Total / Scored Frames) |
|---|---|---:|---:|---|
| Batch 1 — Base Multi-Object (`adv45-v1-dualmask-joint200`) | Automated motion-planned expert (1–16 objects, mixed stacks, randomized lighting) | 200 | 40.0% | Stage 1: 200 eps (`413,814` frames) |
| Batch 2 — Corrective & Perturbed (`adv45-v1-target-joint307`) | Automated expert + scripted start/approach perturbations & recovery | 107 | 21.4% | Stage 2: 307 eps = B1 + B2 (`701,446` frames) |
| Batch 3 — Dense Clutter & Diverse Grasps (`v1-grip-mix`) | Automated expert covering dense 6–16 object tables & diverse rim grasp angles | 98 | 19.6% | Stage 3: 205 eps = B2 + B3 (`562,427` frames) |
| Batch 4 — Targeted High-Stack & RECAP Recovery (`v1-p2-recap300`) | Automated expert + targeted high-stack & RECAP recovery demonstrations | 95 | 19.0% | **Stage 4 (Final): 300 eps = B2 + B3 + B4** (`819,931` total / `728,583` scored frames) |
| **Total Unique Collected Episodes** | **100% Automated Simulated Expert + Scripted Recovery (0% Teleop)** | **500** | **100.0%** | **Final post-training pool: 300 eps (`728,583` scored frames)** |

- **Public Dataset (LeRobot v3.0):** [`wei0516/adv45-v1-p2-recap300`](https://huggingface.co/datasets/wei0516/adv45-v1-p2-recap300) (`300` episodes, `819,931` total / `728,583` scored frames, tagged `v3.0`).
- **Public Model Checkpoint (Pi0.5 BF16 EMA):** [`wei0516/adv45-v1-p2-recap300-pi05-22k`](https://huggingface.co/wei0516/adv45-v1-p2-recap300-pi05-22k) (`22,000` final-stage / `83,000` cumulative steps).
- **Atomic Instruction Distribution in Final Dataset (`300` episodes, `728,583` scored training frames):** `Pick the bowl.` `235,347` (`32.3%`), `Place the bowl.` `36,988` (`5.1%`), `Stack the bowl.` `137,454` (`18.9%`), `Pick the cup.` `187,273` (`25.7%`), and `Place the cup.` `131,521` (`18.0%`). Intentionally perturbed setup frames (`91,348` frames) are masked out of the loss (`--scored_only`) while recovery trajectories (`133,560` frames) and high-layer stack transfers (`83,686` frames) receive `1.5×` loss weighting.

### Model Architecture & Key Training Hyperparameters
- **Backbone Policy:** Pretrained Pi0.5 Vision-Language-Action (VLA) model adapted via **full-parameter fine-tuning** (updating both vision encoder and action expert; no LoRA / no frozen vision backbone) with flow-matching action chunking (`chunk_size = 50`, `10` denoising steps).
- **Observation & Action Contract:**
  - **Visual Inputs:** Elevated front RGB (`480×640×3`) and wrist RGB (`480×640×3`) with target-conditioned visual cues (resized internally to `224×224`, image augmentation disabled).
  - **Proprioceptive & Goal Inputs (14-DoF):** 7 arm joint angles + 2 gripper finger positions + 5 pure-RGB target-relative goal features (`dx, dy, dz, turn, valid`).
  - **Action Output (8-DoF):** 7 absolute arm joint targets (radians) + binary gripper command (`-1` close, `+1` open).

| Hyperparameter | Value (Final Stage `v1-p2-recap300` & Curriculum) | Rationale |
|---|---|---|
| **Learning Rate (Peak → Min)** | **`2.5e-5` → `2.5e-6`** (Cosine decay with linear warmup) | Matches Pi0.5 full-parameter fine-tuning stability; avoids catastrophic forgetting while allowing precise low-LR convergence. |
| **Warmup Steps** | `500` steps (Stages 2–4; `1,000` in Stage 1) | Stabilizes early gradient norms when resuming with new recovery/clutter mixtures. |
| **Batch Size** | **`32` global** (`16` per GPU × `2` GPUs, DDP) | Balances flow-matching gradient variance and H200/H100 throughput without OOM. |
| **Training Steps** | **`22,000` steps** in Final Stage (`~0.97` epoch over `728,583` scored frames); **`83,000` cumulative steps** across 4 stages (`30k + 15k + 16k + 22k`) | Single-epoch annealing over scored frames prevents overfitting to simulator layouts while allowing full LR cosine decay (`2.5e-5 → 2.5e-6`). |
| **Optimizer & Regularization** | `AdamW` (fused), `betas = (0.9, 0.95)`, `eps = 1e-8`, `weight_decay = 0.01`, `grad_clip = 1.0` | Standard stable flow-matching VLA optimization; gradient clipping prevents spike updates on contact transitions. |
| **Precision & EMA** | `FP32` master weights + `BF16` mixed-precision autocast; `EMA decay = 0.999` (`1,000`-step warmup), saved in `BF16` | Training in `FP32` master weights prevents small backbone updates from being rounded away in `BF16`; EMA smooths policy rollouts. |
| **Loss Weighting** | `1.5×` on critical contact phases (`align`, `close`, `lower`, `release`), `1.5×` on high stacks (layers 3–4), `1.5×` on RECAP recovery windows (`1.0×` elsewhere, batch-mean normalized) | Focuses gradient budget on precision grasp alignment, bowl-rim stacking, and error recovery rather than easy free-space transit. |
| **Compute Hardware & Wall Time** | `2× NVIDIA H100` (Stage 1, `7h 13m`) / `2× NVIDIA H200` (Stages 2–4; Final Stage `3h 30m`) | High-bandwidth `2× H200` (141 GB/GPU) enables full-parameter FP32 training without gradient checkpointing (`~0.52s/step`). |

### Extended Data Verification Tool & Real Inspection Results (Section 2.2)
The baseline course verification framework (`packages/data_verification`) verifies Entry Level axes (`object_pose`, `image_augmentation`, `object_property`), which assume single-instruction episodes with `object_position.<name>` columns. To verify our multi-subtask, multi-layer Advanced Level dataset, we **extended `packages/data_verification/`** with a new registered STAR-Gen axis **`cp:LongHorizonSubtaskAxis` (`LH-SUBTASK`)** ([`packages/data_verification/src/data_verification/axes/long_horizon_subtask/`](../packages/data_verification/src/data_verification/axes/long_horizon_subtask/)), complete with OWL ontology (`ontology.ttl`), SHACL validation shapes (`shapes.ttl`), Python coverage verifier (`coverage.py`), SPARQL query ([`queries/subtask_coverage.rq`](../queries/subtask_coverage.rq)), and unit tests ([`tests/test_long_horizon_subtask_verification.py`](../tests/test_long_horizon_subtask_verification.py); all **70/70** unit tests pass).

Running the extended tool directly on our final 300-episode training dataset (`adv45-v1-p2-recap300`, `819,931` total frames / `728,583` scored frames) against [`data_verification/long_horizon_subtask.ttl`](data_verification/long_horizon_subtask.ttl) yields **PASSED (10/10 requirements met, 0 SHACL violations, 0 errors)**:

| Verification Dimension | Target / Factor | Observed Episodes | Observed Scored Frames (Share) | Spec Requirement | Status |
|---|---|---:|---:|---|---|
| Atomic Sub-Task | `Pick the bowl.` | 298 / 300 | 235,347 (32.3%) | `>= 250` eps, `>= 150,000` frames | **met** |
| Atomic Sub-Task | `Pick the cup.` | 298 / 300 | 187,273 (25.7%) | `>= 250` eps, `>= 150,000` frames | **met** |
| Atomic Sub-Task | `Stack the bowl.` | 296 / 300 | 137,454 (18.9%) | `>= 250` eps, `>= 100,000` frames | **met** |
| Atomic Sub-Task | `Place the cup.` | 298 / 300 | 131,521 (18.1%) | `>= 250` eps, `>= 100,000` frames | **met** |
| Atomic Sub-Task | `Place the bowl.` | 298 / 300 | 36,988 (5.1%) | `>= 250` eps, `>= 30,000` frames | **met** |
| Bowl Stack Layer | Layer 1 (`level=0`) | 300 / 300 | 591,129 (81.1%) | `>= 250` eps, `>= 400,000` frames | **met** |
| Bowl Stack Layer | Layer 2 (`level=1`) | 296 / 300 | 53,768 (7.4%) | `>= 250` eps, `>= 40,000` frames | **met** |
| Bowl Stack Layer | Layer 3 (`level=2`) | 287 / 300 | 47,152 (6.5%) | `>= 250` eps, `>= 35,000` frames | **met** |
| Bowl Stack Layer | Layer 4 (`level=3`) | 249 / 300 | 36,534 (5.0%) | `>= 200` eps, `>= 30,000` frames | **met** |
| Contact & Recovery | RECAP Recovery (`recovery=1`) & Critical Phases (`1,2,5,6`) | 300 / 300 | `133,560` (18.3%) / `327,797` (45.0%) | `>= 250` eps, `>= 100k` / `>= 250k` frames | **met** |

![Extended Data Verification Coverage](figures/data_verification_coverage.png)

Full machine-readable verification logs and SPARQL outputs are archived in [`data_verification/`](data_verification/), and complete installation instructions, fixed seeds/panels, train–eval data split, and step-by-step reproducibility checklist are provided in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

### Training Loss Curves
Figure below plots the exact logged flow-matching training loss across all **4 curriculum stages (`83,000` cumulative steps)** and zooms into the **final `22,000`-step RECAP post-training stage (`v1-p2-recap300`)** alongside its cosine learning rate schedule. Initial loss drops rapidly from `0.183` to `0.009` in Stage 1; subsequent stages exhibit a brief warmup bump as harder corrective/recovery mixtures are introduced before annealing smoothly to **`0.005`** (gradient norm `~0.103`) at step `22,000`.

![Training Loss Curves](figures/training_loss_curves.png)

---

## 4. Experimental Setup & Performance Evaluation (Advanced)

### Evaluation Protocol
- **Benchmark Suites (Single-Environment Deterministic Rollout, Fixed Seed `2260001`):**
  1. **`multi40` (40 tables, 336 objects):** Full multi-object benchmark spanning 2, 4, 8, 12, and 16 objects per table (8 tables per complexity tier) with randomized spatial layouts, mixed-color bowl stacks (up to 4 high), and lighting variations.
  2. **`single16` (16 tables, 16 objects):** Isolated single-object skill verification across all 4 object colors and randomized table positions.
- **Metrics Reported:** We strictly separate internal controller completion from **official terminal scoring**, reporting (i) object completion rate, (ii) full-table clear rate, (iii) wrong-basket count, and (iv) per-complexity breakdown.

### Quantitative Results

| Evaluation Suite / Iteration | Tables | Official Object Success | Official Full-Table Clear | Wrong Basket |
|---|---:|---:|---:|---:|
| **`multi40` (Final — Iterative Closed-Loop & Recovery Post-Training)** | **40** | **330 / 336 (98.2%)** | **36 / 40 (90.0%)** | **0** |
| `single16` (Final — Single-Object Sanity) | 16 | 15 / 16 (93.8%)\* | 15 / 16 (93.8%)\* | 0 |
| *`multi40` (Previous Baseline — Pre-Recovery Upgrade)* | *40* | *314 / 336 (93.5%)* | *28 / 40 (70.0%)* | *0* |

> \* In `single16`, all **15/15 started trials achieved 100.0% zero-retry success**; 1 trial (`S05`) terminated at initial perception scan with zero robot actions due to an undetected foreground bowl.
> - **Per-Category Performance (`multi40`):** **168 / 168 cups (100.0%, zero tipped cups)** and **162 / 168 bowls (96.4%)**, with **zero release timeouts** across all 40 tables (reduced from 12 in the previous baseline) and **zero wrong-basket placements**.
> - **Iteration Gain:** Across the identical 40-table benchmark, the evaluation-feedback iteration loop improved per-object placement by **+16 objects** (cutting object failures by **73%**, from 22 to 6) and raised full-table clear rate by **+20.0 percentage points** (**70.0% → 90.0%**, cutting non-full tables by **67%**, from 12 to 4).
> - **Official vs. Controller Metrics:** The controller reported `complete` on 40/40 tables (332/336 internal confirmations, 77,070 total policy steps); all headline scores above strictly reflect the independent official terminal scorer.

#### Breakdown by Table Clutter Complexity (`multi40`, 40 Tables)

| Objects per Table | Tables | Official Object Success | Official Full-Table Clear | Full-Clear Gain vs. Baseline |
|---:|---:|---:|---:|---:|
| 2 | 8 | 16 / 16 (**100.0%**) | 8 / 8 (**100.0%**) | — (100% → 100%) |
| 4 | 8 | 32 / 32 (**100.0%**) | 8 / 8 (**100.0%**) | +12.5 pp (87.5% → 100%) |
| 8 | 8 | 64 / 64 (**100.0%**) | 8 / 8 (**100.0%**) | **+37.5 pp** (62.5% → 100%) |
| 12 | 8 | 92 / 96 (95.8%) | 6 / 8 (75.0%) | +12.5 pp (62.5% → 75.0%) |
| 16 | 8 | 126 / 128 (**98.4%**) | 6 / 8 (**75.0%**) | **+37.5 pp** (37.5% → 75.0%) |

### Qualitative Visual Evidence
- **Before-and-after full-clear comparisons:** [`figures/before_after_full_clear.png`](figures/before_after_full_clear.png) (initial cluttered tabletop vs. cleared baskets on four 16-object full-clear tables: `T10`, `T15`, `T25`, `T40`) and [`figures/highlights_full_clear.png`](figures/highlights_full_clear.png).
- **All 4 remaining non-full cases (initial vs. final):** [`figures/failure_cases_comparison.png`](figures/failure_cases_comparison.png) (honestly showing all 4 non-full tables out of 40: `T04` 11/12, `T05` 15/16, `T20` 15/16 single top-bowl tilt in the green basket, and `T34` 9/12 3-bowl stack tipped during tabletop pick).
- **Full 40-table initial & final grids:** [`figures/multi40_initial_frames.png`](figures/multi40_initial_frames.png) ↔ [`figures/multi40_final_frames.png`](figures/multi40_final_frames.png), plus [`figures/single16_final_frames.png`](figures/single16_final_frames.png).
- **Training loss curves:** [`figures/training_loss_curves.png`](figures/training_loss_curves.png) (full 4-stage curriculum loss across `83,000` steps + zoomed final `22,000`-step stage with cosine LR schedule).
- **Closed-loop rollout videos:** [`videos/`](videos/) (clean unmasked dual-view front + wrist closed-loop executions on 4-, 8-, 12-, and 16-object full-clear tables).

---

## 5. Failure Analysis, Limitations & Key Insights (Discussion)

Across all 40 multi-object tables (336 objects total), **zero wrong-basket placements** and **zero cup failures (168/168 cups = 100%)** occurred, and every 2-, 4-, and 8-object table achieved **100% full-table clear (24/24)**. Only **6 objects (1.8%)** failed across **4 tables**, illustrating how targeted evaluation-feedback iteration directly eliminated the dominant baseline failure modes (red-basket cup tipping, release timeouts, and mixed-color retry flips):

1. **High-Layer Bowl Release Tilt (3/6 errors — `T04`, `T05`, `T20`):** On all three tables, 100% of tabletop items were cleared and every cup stood upright; only a single upper-layer bowl rested slightly askew on the rim of its same-color stack (`upright = 0.70–0.88`).
2. **Tabletop Stack Tip-Over on Grasp (3/6 errors — `T34`):** A single 3-bowl mixed stack tipped onto its side on the tabletop during unstacking, leaving those 3 bowls unpickable while all remaining 9 items succeeded cleanly.

### Key Takeaways & Future Directions
- **Closed-Loop Feedback Driven Iteration Works:** Diagnosing the baseline's 70% full-clear plateau revealed that zero-retrain inference/planning adjustments could eliminate cup tipping and release timeouts, while breaking the stacked-bowl placement ceiling required coupling drift-free held-object target conditioning with targeted corrective demonstrations and recovery-weighted post-training—lifting 16-object full-clear rate from **37.5% to 75.0%** and overall 40-table full-clear rate from **70.0% to 90.0%**.
- **Train–Eval Cadence & Geometry Parity:** Matching inference replanning horizons to release dwell dynamics cut release timeouts from **12 → 0**, while enforcing train–eval geometric consistency in held-object target localization eliminated close-window tracking drift.
- **Future Work:** Extending this validated pure-RGB two-loop VLA architecture to richer multi-stage food-court clearing (V2: liquid/trash pouring, cutlery sorting, and tray handling) and sim-to-real deployment on physical manipulator hardware.

---

## References

1. Physical Intelligence, *"$\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization,"* arXiv:2504.16054, 2025. https://arxiv.org/abs/2504.16054
2. K. Black et al. (Physical Intelligence), *"$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control,"* arXiv:2410.24164, 2024. https://arxiv.org/abs/2410.24164
3. *"SADP: Subgoal-Aware Diffusion Policy for Long-Horizon Manipulation Learned from Foundation Model Generated Demonstrations,"* IEEE Robotics and Automation Letters (RA-L).
4. R. Cadene et al., *"LeRobot: State-of-the-Art Machine Learning for Real-World Robotics in PyTorch,"* 2024. https://github.com/huggingface/lerobot
5. M. Mittal et al., *"Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning,"* arXiv:2511.04831, 2025. https://arxiv.org/abs/2511.04831
6. LightwheelAI, *"LeIsaac: Teleoperation and Data Collection with LeRobot in Isaac Lab."* https://github.com/LightwheelAI/leisaac
7. J. Gao et al., *"A Taxonomy for Evaluating Generalist Robot Manipulation Policies (STAR-Gen),"* IEEE Robotics and Automation Letters (RA-L), arXiv:2503.01238, 2026. https://arxiv.org/abs/2503.01238
8. H. Wang et al., *"Towards Generalizable Robotic Data Flywheel: High-Dimensional Factorization and Composition (F-ACIL),"* arXiv:2603.25583, 2026. https://arxiv.org/abs/2603.25583
9. S. Belkhale, Y. Cui, and D. Sadigh, *"Data Quality in Imitation Learning,"* NeurIPS, 2023. https://arxiv.org/abs/2306.02437
10. *"HELM: Harness-Enhanced Long-horizon Memory for Vision-Language-Action Manipulation,"* arXiv:2604.18791. https://arxiv.org/abs/2604.18791
11. *"If at First You Don't Succeed, Backtrack: Lightweight Recovery for Frozen VLAs,"* arXiv:2610.32941. https://arxiv.org/abs/2610.32941
12. *"SkillMimicGen: Automated Demonstration Generation for Efficient Skill Learning and Deployment,"* arXiv:2410.18907. https://arxiv.org/abs/2410.18907
13. M. Dalal, T. Chiruvolu, D. Chaplot, and R. Salakhutdinov, *"Plan-Seq-Learn: Language Model Guided RL for Solving Long Horizon Robotics Tasks,"* ICLR, 2024. https://arxiv.org/abs/2405.01534
14. *"Dream What I Can: Sparse Visual Planning for Long-Horizon Robot Manipulation (DreamCan),"* arXiv:2610.24981. https://arxiv.org/abs/2610.24981
15. M. Held and R. M. Karp, *"A Dynamic Programming Approach to Sequencing Problems,"* Journal of the Society for Industrial and Applied Mathematics, vol. 10, no. 1, pp. 196–210, 1962.
16. C. Chi et al., *"Diffusion Policy: Visuomotor Policy Learning via Action Diffusion,"* Robotics: Science and Systems (RSS), 2023. https://arxiv.org/abs/2303.04137
17. Physical Intelligence, *"$\pi^*_{0.6}$: a VLA That Learns From Experience (RECAP),"* arXiv:2511.14759, 2025. https://arxiv.org/abs/2511.14759
