# Advanced Level (V1) — Installation, Source Map, Data Split & Reproducibility Guide

This guide documents all **Section 2.2** engineering deliverables for the Advanced Level (**Multi-Object Tableware Sorting & Stacking**, `color16` V1), enabling full verification and reproduction of data collection, extended RDF/SHACL dataset verification, 4-stage Pi0.5 training, and 40-table official closed-loop evaluation.

---

## 1. Complete Source Code Map

| Component | Repository Path | Purpose |
|---|---|---|
| **Simulation Environment, 3D Assets & Official Scorer** | [`advanced_v1/env/`](env/color16/README.md), [`advanced_v1/env/evaluate_color16.py`](env/evaluate_color16.py), [`packages/simulator/src/simulator/tasks/tableware_sorting_multi/`](../packages/simulator/src/simulator/tasks/tableware_sorting_multi/), [`packages/simulator/assets/scenes/tableware_sorting/objects/`](../packages/simulator/assets/scenes/tableware_sorting/objects/) | Isaac Lab `tableware_sorting` / `tableware_sorting_multi` tasks, self-contained procedural 3D meshes (`Bowl/bowl.usda`, `Cup/cup.usda`), `Diagnostic-Color16-Scene-v0` scene setup (`color16/scene.py`), 1–16 object mixed-stack layout generator, dual-view target mask rendering (`adv45_dual_mask.py`), and independent official terminal scorer (`evaluate_color16.py`). |
| **Automated Data Collection** | [`advanced_v1/datagen/`](datagen/) | Automated motion-planned expert + scripted perturbation/recovery data collection (`collect_color16_lerobot.py`, `color16_sim_worker.py`, `merge_color16_lerobot.py`) in LeRobot v3.0 format (`30 fps`, dual `480×640` RGB + 14-DoF state + 8-DoF joint actions + `subtask.{phase,valid,level,recovery}`). |
| **Extended Data Verification Tool (STAR-Gen RDF/SHACL)** | [`packages/data_verification/src/data_verification/axes/long_horizon_subtask/`](../packages/data_verification/src/data_verification/axes/long_horizon_subtask/), [`advanced_v1/data_verification/long_horizon_subtask.ttl`](data_verification/long_horizon_subtask.ttl), [`queries/subtask_coverage.rq`](../queries/subtask_coverage.rq) | Extends the course `data_verification` framework with `cp:LongHorizonSubtaskAxis` (`LH-SUBTASK`) verifying all 5 atomic instructions, 1–4 layer bowl stacks, critical contact phases, and RECAP recovery coverage. |
| **4-Stage Pi0.5 Training Scripts** | [`advanced_v1/training/`](training/) | Full-parameter Pi0.5 fine-tuning across all 4 stages (`train_pi05_optimized.py`, `train_pi05_target.py`, `train_pi05_grip.py`, `train_pi05_p2_recap.py`, and 4 `.sbatch` scripts; FP32 master weights, BF16 autocast, EMA `0.999`, `83,000` cumulative steps). |
| **Closed-Loop Evaluation & Controller** | [`advanced_v1/eval/`](eval/README.md), [`advanced_v1/lib/`](lib/), [`advanced_v1/env_setup.sh`](env_setup.sh) | Pure-RGB closed-loop evaluator (`eval_adv45_joint.py`), SAM 3.1 segmentation (`scan_r3.py`), dependency graph & risk-aware DP planner (`network_r3.py`), atomic SADP handoff (`handoff_r3.py`), cross-transfer memory (`table_memory.py`), basket verifier (`helm_verifier.py`), simulator bridges (`sim143.py`, `sim_fresh.py`, `sim91.py`), and all transitive helper libraries (`lib/`, zero unresolved internal imports). |
| **Fixed Evaluation Benchmark Panels** | [`advanced_v1/eval/panels/`](eval/panels/) | Exact deterministic test layouts for `multi40` (`multi20_panel_a.json` T01–T20 + `multi20_panel_b.json` T21–T40) and `single16` (`single16_panel.json` S01–S16). |
| **Verification Results & Official Scores** | [`data_verification/`](data_verification/), [`scores/`](scores/), [`figures/`](figures/), [`videos/`](videos/) | Real RDF/SHACL verification logs, SPARQL outputs, per-table official JSON scores, training loss curves, and clean unmasked rollout videos. |

---

## 2. Environment & Installation

### A. Host CPU Environment (Data Verification, Unit Tests, LeRobot Tools)
```bash
# From repository root (requires Python 3.11 + uv + ffmpeg)
make install-dev
```

### B. Simulation & Closed-Loop Evaluation Environment (Local RTX 3090 / 24 GB VRAM)
```bash
# Installs Isaac Sim 5.1 / Isaac Lab 2.3 + PyTorch + SAM 3.1 + LeRobot 0.4.4 inference runtime
make install-sim
```
- **Public Hugging Face Dataset (Final Stage-4 LeRobot v3.0):** [`wei0516/adv45-v1-p2-recap300`](https://huggingface.co/datasets/wei0516/adv45-v1-p2-recap300) (`300` episodes, `819,931` frames, tagged `v3.0`)
- **Model Checkpoints Required for Inference:**
  - Fine-tuned Pi0.5 V1 checkpoint: [`wei0516/adv45-v1-p2-recap300-pi05-22k`](https://huggingface.co/wei0516/adv45-v1-p2-recap300-pi05-22k) (`v1-p2-recap300/022000/pretrained_model`, ~7.0 GB BF16 EMA)
  - Pretrained SAM 3.1 multiplex checkpoint (`facebook/sam3.1`, used strictly for pure-RGB perception)

### C. Multi-GPU Training Environment (Nano5 Slurm Cluster, 2× H100 / 2× H200)
- `PyTorch 2.7.0+cu126`, `LeRobot 0.4.4`, `Transformers 4.53.3`, `Accelerate 1.16.0`, `CUDA 12.6`
- Base pretrained backbone: `pi05_base` (`lerobot/pi05_base`)

---

## 3. Evaluation Configuration, Fixed Seeds & Train/Eval Data Split

### Fixed Random Seeds
- **Training seed (all 4 stages):** `--seed 1000`
- **Closed-loop evaluation seed (`multi40` & `single16`):** `--seed 2260001` (per-trial PyTorch RNG seeded deterministically as `2260001 + trial_index`)

### Strict Train / Evaluation Data Split
- **Training Pool (500 unique simulated episodes, 0% overlap with evaluation panels):**
  - Batch 1 (`adv45-v1-dualmask-joint200`): `200` episodes (`413,814` frames) — Stage 1 (`30,000` steps)
  - Batch 2 (`adv45-v1-target-joint307` addition): `107` episodes — Stage 2 uses `B1 + B2 = 307` episodes (`701,446` frames, `15,000` steps)
  - Batch 3 (`v1-grip-mix` addition): `98` episodes — Stage 3 uses `B2 + B3 = 205` episodes (`562,427` frames, `16,000` steps)
  - Batch 4 (`v1-p2-recap300` addition): `95` episodes — **Stage 4 (Final) uses `B2 + B3 + B4 = 300` episodes (`819,931` total / `728,583` scored frames, `22,000` steps)**
- **Held-Out Evaluation Panels (56 fixed tables, 352 objects total — never seen during training):**
  - **`multi40` Panel A (`T01–T20`)**: [`advanced_v1/eval/panels/multi20_panel_a.json`](eval/panels/multi20_panel_a.json) — 20 tables (`4` tables each of 2, 4, 8, 12, 16 objects; `168` objects)
  - **`multi40` Panel B (`T21–T40`)**: [`advanced_v1/eval/panels/multi20_panel_b.json`](eval/panels/multi20_panel_b.json) — 20 completely fresh unseen tables (`4` tables each of 2, 4, 8, 12, 16 objects; `168` objects)
  - **`single16` (`S01–S16`)**: [`advanced_v1/eval/panels/single16_panel.json`](eval/panels/single16_panel.json) — 16 isolated single-object tables (`4` per color)
- **Disjointness Guarantee:** Every evaluation table layout is frozen in `advanced_v1/eval/panels/*.json` and verified at runtime via `layout_hash()` inside `sim143.py` / `sim_fresh.py`; none of these layouts appear in any of the 500 training episodes.

---

## 4. End-to-End Reproducibility Checklist

- [x] **Step 0 — Configure Portable `PYTHONPATH` (Required Once per Shell):**
  ```bash
  source advanced_v1/env_setup.sh
  ```

- [x] **Step 1 — Verify Unit Tests & Extended Data Verification Tool (CPU, ~25 s):**
  ```bash
  PYTHONPATH=packages/data_verification/src uv run pytest -q \
    tests/test_long_horizon_subtask_verification.py \
    tests/test_object_position_coverage.py \
    tests/test_image_augmentation_and_object_property.py
  ```
  *Expected:* `70 passed` (including both Entry Level axes and the new Advanced Level `LongHorizonSubtaskAxis`).

- [x] **Step 2 — Run Extended RDF/SHACL/SPARQL Data Verification on Training Dataset (CPU, ~5 s):**
  ```bash
  PYTHONPATH=packages/data_verification/src uv run python -c "
  from pathlib import Path
  from data_verification.store import ingest_dataset
  from data_verification.verify import verify_store
  from data_verification.query import query
  store, _ = ingest_dataset(Path('/path/to/adv45-v1-p2-recap300'), stores=Path('stores'), name='adv45-v1-p2-recap300', task='tableware_sorting_v1')
  res = verify_store(store, [Path('advanced_v1/data_verification/long_horizon_subtask.ttl')])
  assert res.passed
  print(query(store, Path('queries/subtask_coverage.rq').read_text(), fmt='table'))
  "
  ```
  *Verified Output Saved:* [`data_verification/verify_report.txt`](data_verification/verify_report.txt), [`data_verification/verify_report.json`](data_verification/verify_report.json), [`data_verification/sparql_subtask_coverage.txt`](data_verification/sparql_subtask_coverage.txt) — **10/10 requirements PASSED (`0` violations, `0` errors)**.

- [x] **Step 3 — Data Collection (Automated Expert in Isaac Sim):**
  ```bash
  python advanced_v1/datagen/collect_color16_lerobot.py --num-episodes 200 --out /path/to/dataset
  ```

- [x] **Step 4 — 4-Stage Full-Parameter Pi0.5 Fine-Tuning (Nano5 `2× H100` / `2× H200`):**
  ```bash
  sbatch advanced_v1/training/train_adv45_v1_dualmask_joint200_pi05.sbatch   # Stage 1: 30,000 steps (200 eps)
  sbatch advanced_v1/training/train_adv45_v1_target_joint307_pi05.sbatch     # Stage 2: 15,000 steps (307 eps)
  sbatch advanced_v1/training/train_v1_grip_mix.sbatch                       # Stage 3: 16,000 steps (205 eps)
  sbatch advanced_v1/training/train_v1_p2_recap300.sbatch                    # Stage 4: 22,000 steps (300 eps, final loss 0.005)
  ```

- [x] **Step 5 — Deterministic Closed-Loop Official Evaluation (`multi40` + `single16`, RTX 3090):**
  ```bash
  # Panel A (T01-T20)
  python advanced_v1/eval/eval_adv45_joint.py \
    --suite multi20 --check-placed-exit --diagnostics \
    --pick-horizon 16 --place-horizon 12 --near-horizon 4 \
    --hover-horizon 48 --grasp-horizon 32 --known-radius \
    --place-hover-horizon 12 --release-horizon 16 \
    --risk-dp --helm-recover --settle --max-retries 3 \
    --checkpoint /path/to/v1-p2-recap300/022000/pretrained_model \
    --out /path/to/runs/multi20_a --seed 2260001

  # Panel B (T21-T40) — add --fresh-panel
  python advanced_v1/eval/eval_adv45_joint.py ... --fresh-panel --out /path/to/runs/multi20_b --seed 2260001

  # Single-object sanity (S01-S16)
  python advanced_v1/eval/eval_adv45_joint.py --suite single16 ... --out /path/to/runs/single16 --seed 2260001
  ```
  *Verified Official Score:* `multi40 = 330/336 (98.2%)`, **`36/40 (90.0%)` full clear**, `0` wrong basket, `168/168 (100%)` cups, `162/168 (96.4%)` bowls.
