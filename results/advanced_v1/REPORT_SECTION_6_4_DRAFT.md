# Advanced Level (V1) — Section 6.4 English Report Draft (Architecture & Experimental Setup)

This document provides concise, copy-paste-ready **English** sections aligned with **Section 6.4 (Report Format)** of the course project specification (*Course Project: Robot Learning from Evaluation Feedback*). It describes the task motivation, high-level system architecture, evaluation protocol, quantitative/qualitative results, and error analysis without exposing proprietary low-level implementation code.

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
- **Stage 1 — Pure-RGB Perception & Cross-Transfer Scene Memory:** Estimates visible cups, 1–4 layer mixed-color bowl stacks, colors, and tilted rims solely from front RGB, while maintaining persistent tabletop column state across sequential transfers to recover from transient unstacking occlusions.
- **Stage 2 — High-Level Dependency & Task Planning:** Models spatial blocking and vertical stacking dependencies to choose a safe unstacking/clearance order, an unobstructed grasp approach direction, and destination basket slots (green basket: same-color bowl stacks up to 4 high; red basket: non-stacking upright cup rows).
- **Stage 3 — Target-Conditioned Dual-View Prompting & Goal Conditioning:** Disambiguates the single active target among up to 16 visually identical items by projecting compact visual target cues onto both front and wrist views, paired with a pure-RGB goal-relative offset and five fixed atomic sub-task instructions (`Pick/Place/Stack the bowl.`, `Pick/Place the cup.`).
- **Stage 4 — Full-Parameter Pi0.5 VLA Policy (End-to-End Motion Execution):** A full-parameter fine-tuned Pi0.5 policy predicts 50-step action chunks directly in native 8-DoF absolute joint space (7 arm joint targets + gripper), executing every physical manipulation phase end-to-end (approach, grasp, lift, carry, place/stack, and basket withdrawal).
- **Stage 5 — Kinematic Safety Guard & Closed-Loop Recovery:** Enforces joint limits, per-step motion bounds, and table/self-collision checks; retries or defers stalled picks, verifies clean basket withdrawal, and loops back to Stage 1 to re-observe the tabletop until cleared.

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

## 3. Policy Training Overview

- **Backbone Policy:** Pretrained Pi0.5 Vision-Language-Action (VLA) model adapted via **full-parameter fine-tuning** (updating both vision encoder and action expert) with flow-matching action chunking (50-step action chunk).
- **Observation & Action Contract:**
  - **Visual Inputs:** Elevated front RGB (`480×640×3`) and wrist RGB (`480×640×3`) with target-conditioned visual cues.
  - **Proprioceptive & Goal Inputs:** 9-DoF measured Franka joint & finger positions plus compact pure-RGB target-relative goal features.
  - **Action Output:** 8-DoF absolute joint-position targets (7 arm joints in radians + binary gripper command).
- **Training Strategy:** Multi-stage fine-tuning combining base multi-object demonstrations with targeted clutter/recovery demonstrations, using exponential moving average (EMA) weights, critical-phase loss emphasis on contact-rich alignment/grasp/placement stages, and full-precision master weights with `bfloat16` mixed precision for numerical stability.

---

## 4. Experimental Setup & Performance Evaluation (Advanced)

### Evaluation Protocol
- **Benchmark Suites (Single-Environment Deterministic Rollout, Fixed Seed `2260001`):**
  1. **`multi40` (40 tables, 336 objects):** Full multi-object benchmark spanning 2, 4, 8, 12, and 16 objects per table (8 tables per complexity tier) with randomized spatial layouts, mixed-color bowl stacks (up to 4 high), and lighting variations.
  2. **`single16` (16 tables, 16 objects):** Isolated single-object skill verification across all 4 object colors and randomized table positions.
- **Metrics Reported:** We strictly separate internal controller completion from **official terminal scoring**, reporting (i) object completion rate, (ii) full-table clear rate, (iii) wrong-basket count, and (iv) per-complexity breakdown.

### Quantitative Results

| Evaluation Suite | Tables | Official Object Success | Official Full-Table Clear | Wrong Basket |
|---|---:|---:|---:|---:|
| **`multi40` (Multi-Object 40 Tables)** | **40** | **314 / 336 (93.5%)** | **28 / 40 (70.0%)** | **0** |
| `single16` (Single-Object Sanity) | 16 | 16 / 16 (**100.0%**) | 16 / 16 (**100.0%**) | 0 |

#### Breakdown by Table Clutter Complexity (`multi40`, 40 Tables)

| Objects per Table | Tables | Official Object Success | Official Full-Table Clear |
|---:|---:|---:|---:|
| 2 | 8 | 16 / 16 (100.0%) | 8 / 8 (100.0%) |
| 4 | 8 | 31 / 32 (96.9%) | 7 / 8 (87.5%) |
| 8 | 8 | 60 / 64 (93.8%) | 5 / 8 (62.5%) |
| 12 | 8 | 91 / 96 (94.8%) | 5 / 8 (62.5%) |
| 16 | 8 | 116 / 128 (90.6%) | 3 / 8 (37.5%) |

### Qualitative Visual Evidence
- **Before-and-after full-clear comparisons:** [`figures/before_after_full_clear.png`](figures/before_after_full_clear.png) (initial cluttered tabletop vs. cleared baskets on 12- and 16-object full-clear tables) and [`figures/highlights_full_clear.png`](figures/highlights_full_clear.png).
- **Representative failure cases (initial vs. final):** [`figures/failure_cases_comparison.png`](figures/failure_cases_comparison.png) (illustrating cup tipping `T15`, top-bowl slip `T19`, stacked-bowl color confusion `T34`, 4-layer stack transit contact `T40`, and crowded-slot blockage `T05`).
- **Full 40-table initial & final grids:** [`figures/multi40_initial_frames.png`](figures/multi40_initial_frames.png) ↔ [`figures/multi40_final_frames.png`](figures/multi40_final_frames.png), plus [`figures/single16_final_frames.png`](figures/single16_final_frames.png).
- **Closed-loop rollout videos:** [`videos/`](videos/) (dual-view front + wrist closed-loop executions on 4-, 8-, and 12-object full-clear tables).

---

## 5. Failure Analysis, Limitations & Key Insights (Discussion)

Across all 40 multi-object tables (336 objects total), **zero wrong-basket placements** occurred, and every single object was successfully grasped (no unrecoverable grasp failure). The 22 lost objects (6.5%) highlight the compounding error dynamics of long-horizon manipulation (achieving 90% full-table clear on 16-object tables requires a per-object error rate below ~0.7%):

1. **Low-Altitude Placement Precision (11/22 errors):** Seven cups tipped due to slight lateral placement dispersion near adjacent cups in the crowded red basket, and four high-layer stacked bowls (levels 3–4) slipped or misaligned on release.
2. **Long-Horizon Clutter Transit & Workspace Coupling (5/22 errors):** Four objects were lost on a single table when the learned carry trajectory grazed a 4-layer bowl stack on the tabletop, and one final cup slot became kinematically blocked between two already-placed cups.
3. **Edge-Case Perception & Recovery Accounting (6/22 errors):** Transient color confusion on gray bowls stacked directly atop black bowls (3 objects) and unrecorded slot occupation after release timeouts (3 objects).

### Key Takeaways & Future Directions
- **Compounding Error vs. Per-Object Reliability:** Even at **93.5% per-object accuracy**, long-horizon 16-object tables exhibit a sharp gap between per-object success (90.6%) and full-table clear (37.5%), emphasizing the importance of tail-error elimination over average accuracy.
- **Train–Eval Cadence Parity:** Closed-loop action-chunking horizons strongly interact with demonstration dwell durations; matching inference replanning cadence to grasp/release dynamics is critical for avoiding both open-loop drift and dwell-restart timeouts.
- **Future Work:** Incorporating low-altitude corrective placement demonstrations (for both cups and 3–4 layer bowl stacks), improving post-release verification/bookkeeping, and exploring experience-driven policy self-improvement (e.g., RECAP / $\pi^*_{0.6}$) and real-world tabletop transfer.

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
