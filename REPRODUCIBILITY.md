# Reproducibility Checklist

[繁體中文](REPRODUCIBILITY_zh.md) | **English**

This document lists the environment, data, commands, and seeds needed to reproduce the final model ACT-V6 and its evaluation results. For the methods, definitions, and analysis, see [README.md](README.md).

Reproduction is divided into five levels by the resources they need. Each level can be run on its own:

| Level | Content | Resources | Approximate time | Section |
|---:|---|---|---|---|
| 1 | Recompute all statistics from the evaluation logs | CPU | 1 second | [Section 3](#3-recomputing-the-statistics) |
| 2 | Evaluate the final model again | GPU, simulator | 12 minutes per 50 trials | [Section 4](#4-evaluating-the-final-model) |
| 3 | Verify the data quality again | CPU | A few minutes | [Section 5](#5-verifying-the-data-quality) |
| 4 | Retrain the model | GPU | 3.6 hours | [Section 6](#6-retraining-the-model) |
| 5 | Collect new data with the same settings | GPU, simulator | About 2 hours per 100 demonstrations | [Section 7](#7-collecting-new-data) |

The times were measured on the workstation in Section 1.

## 1. Environment

| Item | Specification or version |
|---|---|
| Operating system | Ubuntu 22.04.4 LTS |
| CPU, memory | Intel Core i7-13700, 32 GB |
| GPU | NVIDIA RTX 4080 (16 GB), driver 575.64.03 |
| Data collection and evaluation (`.venv-sim`) | Isaac Sim 5.1.0, Isaac Lab 2.3.2 (submodule `4df6560`), LeIsaac 0.4.0, PyTorch 2.7.0+cu128 |
| Data verification and training (`.venv`) | Python 3.11.18, LeRobot 0.4.4, PyTorch 2.7.0+cu126 |
| Course framework | Modified from commit `60e3e6e` of the course repository; `eval/` is unmodified |

Installation is the same as for the course framework; see [Getting Started](docs/getting_started.md). Run all commands below in the project root.

## 2. Datasets and Model

### 2.1 Versions

| Hugging Face repository | Type | Commit |
|---|---|---|
| `chenpin716/act-cutlery-v6` | Model | `cf1c79848b5ed64031b4c465a8392196266e296f` |
| `chenpin716/cutlery-v6` | Dataset | `ddf277f26e8f8a086714f4888003a397250fa848` |
| `chenpin716/cutlery-v3` | Dataset | `804a5fcaf3263d12a79d53942bf1c931a39a59eb` |
| `chenpin716/cutlery-v2` | Dataset | `3e15c80710e3dd9043d57ac255ba63536af757e8` |
| `chenpin716/cutlery-v1` | Dataset | `ce404f3aeaf884c75369be1118a1c16ca415aabc` |

### 2.2 Download and Verification

```bash
.venv/bin/hf download chenpin716/act-cutlery-v6 --revision cf1c79848b5ed64031b4c465a8392196266e296f \
  --local-dir checkpoints/act-cutlery-v6
.venv/bin/hf download chenpin716/cutlery-v6 --repo-type dataset --revision ddf277f26e8f8a086714f4888003a397250fa848 \
  --local-dir datasets/local/cutlery-v6
sha256sum checkpoints/act-cutlery-v6/model.safetensors eval/cutlery_arrangement_eval.py report/selfmade_eval/*.py
```

| File | SHA-256 |
|---|---|
| `checkpoints/act-cutlery-v6/model.safetensors` | `80b3331d258db5e92887ff27df11f394c036a685c20018f5a1ab16cbf4b3a190` |
| `eval/cutlery_arrangement_eval.py` | `2c2ad6fb6992191412cba1bcb79f7595c2c5705fd716261453fa216f7d160664` |
| `report/selfmade_eval/cutlery_wide_eval.py` | `031a6aef43c0bd80746179a6c4f8463fbf7149191840f128427ad454e55ab975` |
| `report/selfmade_eval/cutlery_near_eval.py` | `c3b5149a19133591a97030ca1e3b7f6123f6a6e32ff61992355a37978b77593e` |

The hashes of the three evaluation files match the `eval_sha256` field in the first line of each evaluation log.

### 2.3 Collection Settings of the Datasets

| Dataset | Demonstrations | Source | `--cutlery_profile` and `--seed` |
|---|---:|---|---|
| V1 | 100 | `cutlery-v1` | `baseline`; no seed given |
| V2 | 100 | `cutlery-v2` | `positions-light`, 173 |
| V3 | 200 | `cutlery-v3` | `positions-light`, 301 (100 demonstrations); `public-light`, 302 (100 demonstrations) |
| V4 | 200 | Demonstrations 0–199 of `cutlery-v6` | `public-light`, 401–404 (50 each) |
| V5 | 300 | Demonstrations 0–299 of `cutlery-v6` | V4, plus `positions-light`, 501 and 502 (50 each) |
| **V6** | **400** | **`cutlery-v6`** | V5, plus `near-public-light`, 701 and 702 (35 each); `near-positions-light`, 703 (30) |

- V4 and V5 are the first 200 and the first 300 demonstrations of V6 and were therefore not uploaded separately.
- The demonstration strategy was changed three times, and the repository keeps only the final version. Collecting again with the current code therefore does not give the same V1–V5. **To reproduce the training results, download the published datasets.**

### 2.4 Demonstrations Used for Training

| Dataset | Used | Indices | Reason for exclusion |
|---|---:|---|---|
| V1–V4 | All | – | – |
| V5 | 298 | [v5_train_episodes.json](report/repro/v5_train_episodes.json) | In 2, the plate was pushed during execution |
| V6 | 366 | [v6_train_episodes.json](report/repro/v6_train_episodes.json) | In 31, the fork grasp point differs from change C by more than 1 cm; in 3, the plate was pushed during execution |

## 3. Recomputing the Statistics

```bash
.venv/bin/python report/compute_statistics.py
```

The program reads only the tables in [report/repro/](report/repro/). It prints the success rates, confidence intervals, paired tests, failure classification, coverage counts, and state-machine results cited in the README, and it updates [results.tsv](report/repro/results.tsv). Its console output is in Chinese and has ten numbered sections.

| Table | Rows | Content |
|---|---:|---|
| [results.tsv](report/repro/results.tsv) | 13 | Successes, success rate, and 95% confidence interval of each model on each evaluation |
| [episode_outcomes.tsv](report/repro/episode_outcomes.tsv) | 1,200 | Per-trial outcomes and trajectory measures of the 24 evaluation logs |
| [initial_conditions.tsv](report/repro/initial_conditions.tsv) | 800 | Start positions, lighting, reference wording, and release heights of each demonstration |
| [state_machine_trials.tsv](report/repro/state_machine_trials.tsv) | 5,900 | Single-attempt outcomes of the state machine before and after the changes to the strategy |
| [training_loss.tsv](report/repro/training_loss.tsv) | 4,900 | Training loss of the seven models, one row per 100 steps |

Positions and heights are in centimeters. The origin of the horizontal coordinates is the initial position of the plate center. `episode` and `trial` start at 0. The main fields of `episode_outcomes.tsv` are:

| Field | Definition |
|---|---|
| `test` | Evaluation: `public`, `extended` (extended-range), `close` (close-range) |
| `knife_lift`, `fork_lift` | Maximum rise of the utensil after 1 s |
| `knife_height_13s` | Height of the knife at 13 s relative to its height at 1 s |
| `fork_rest_height` | Height of the fork origin relative to the plate origin at 1 s; −0.37 when the fork lies flat on the table |
| `first_grasp_height`, `first_grasp_dx` | Height and lateral offset of the midpoint between the fingers relative to the initial position of the fork when the gripper first closes (only for ACT-V4 to ACT-V6, which pick the fork first) |
| `fork_shift_before_grasp` | Displacement of the fork before the gripper first closes |
| `fork_release_height`, `fork_release_dx` | Height above the final height at which the fork is released, and its lateral displacement during the fall |
| `plate_shift`, `plate_dx`, `plate_dy` | Displacement of the plate at the end of the trial |
| `plate_move_delay_s` | Time from the first closing of the gripper until the plate has moved more than 1 cm (s) |
| `gripper_closed_end` | Gripper command at the end of the trial: 1 closed, 0 open |
| `fork_end_x`, `fork_end_y`, `knife_end_x`, `knife_end_y` | Displacement of the utensil from the current position of the plate at the end of the trial |

The evaluation of DP-V1 did not record trajectories, so its trajectory measures are blank. The tables were exported from the raw trajectories by [export_records.py](report/export_records.py). The raw trajectory files are too large to include in the repository. The figures can be redrawn with [make_readme_figs.py](report/make_readme_figs.py) (add `en` for the English version); some of them need the local datasets and verification results, as described in that file.

## 4. Evaluating the Final Model

```bash
source scripts/sim_env.sh
for seed in 42 43 44 45 46 47; do
  python scripts/rollout.py --task=eval/cutlery_arrangement_eval.py --policy_type=lerobot-act \
    --policy_checkpoint_path=checkpoints/act-cutlery-v6 \
    --device=cuda --enable_cameras --headless --eval_rounds=50 --num_envs=4 --seed=$seed
done
```

`--num_envs` must stay at 4; otherwise the same seed gives different initial conditions. For our own evaluations, change `--task` to `report/selfmade_eval/cutlery_wide_eval.py` (extended-range) or `report/selfmade_eval/cutlery_near_eval.py` (close-range) and use seed 42.

| Evaluation | Seeds | Expected successes |
|---|---|---|
| Public | 42, 43, 44, 45, 46, 47 | 49, 49, 49, 50, 50, 49 (50 trials each), 296/300 in total |
| Extended-range (ours) | 42 | 49/50 |
| Close-range (ours) | 42 | 49/50 |

Simulation and inference are not fully deterministic, so a repeated run can differ by 1–2 trials. On December 30, 2026, we downloaded the model again from Hugging Face and repeated the evaluation with seed 42. The result was again 49/50, but a different trial failed: `episode` = 1 in the official evaluation and `episode` = 45 in the repeated one.

## 5. Verifying the Data Quality

```bash
.venv/bin/python scripts/store.py ingest --dataset datasets/local/cutlery-v6
.venv/bin/python scripts/store.py verify --store stores/cutlery-v6 --spec my_specs/cutlery_arrangement/*.ttl
```

Expected result: the fork position, the knife position, and the lighting each meet the requirement in 9/9 cells. There are 393 name references, which meets the requirement, and 7 color references, which is below the required 10.

## 6. Retraining the Model

```bash
ACCELERATE_MIXED_PRECISION=bf16 .venv/bin/lerobot-train \
  --dataset.repo_id=local/cutlery-v6 --dataset.root=datasets/local/cutlery-v6 \
  --dataset.episodes="$(cat report/repro/v6_train_episodes.json)" \
  --policy.type=act --policy.chunk_size=100 --policy.n_action_steps=100 \
  --policy.device=cuda --policy.push_to_hub=false \
  --output_dir=outputs/train/cutlery-v6-act-80000 --wandb.enable=false \
  --steps=80000 --batch_size=16 --num_workers=6 --log_freq=100 --eval_freq=0 --save_freq=10000 --seed=42
```

We always use the last checkpoint (step 80,000) and never select a checkpoint by its evaluation result. The other models differ as follows:

| Model | Differences from the command above |
|---|---|
| ACT-V5 | Dataset V5 (demonstrations 0–299 of `cutlery-v6`); `--dataset.episodes` reads `v5_train_episodes.json` |
| ACT-V4 | Dataset V4 (demonstrations 0–199 of `cutlery-v6`); no `--dataset.episodes` |
| ACT-V3 | Dataset `cutlery-v3`; no `--dataset.episodes` |
| DP-V1, DP-V2, DP-V3 | Datasets `cutlery-v1`, `cutlery-v2`, `cutlery-v3`; `--policy.type=diffusion`, `--batch_size=8`, `--num_workers=4`; 50,000, 20,000, and 100,000 steps; no `--dataset.episodes`, `--policy.chunk_size`, or `--policy.n_action_steps`; no mixed precision |

LeRobot takes the normalization statistics from the whole dataset, regardless of `--dataset.episodes`. We trained ACT-V4 and ACT-V5 on separate datasets, whose standard deviations of states and actions differ from those of V6 by up to about 10% and 5%, respectively. To obtain the same normalization statistics, first use the `split` operation of `lerobot-edit-dataset` to extract the corresponding demonstrations from `cutlery-v6`, instead of only selecting them with `--dataset.episodes`.

GPU computation is not fully deterministic, and we did not quantify the randomness of training. A retrained model is therefore not guaranteed to have the same success rate.

## 7. Collecting New Data

The command below collected the last batch of demonstrations of V6. The other batches differ only in `--cutlery_profile`, `--seed`, and the number of demonstrations.

```bash
source scripts/sim_env.sh
python scripts/datagen/generate.py --task HCIS-CutleryArrangement-SingleArm-v0 \
  --num_envs 4 --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id local/cutlery-new \
  --cutlery_profile near-positions-light --seed 703 --num_demos 90 --min_successes 30
```

| `--cutlery_profile` | Initial conditions |
|---|---|
| `baseline` | Course default range |
| `public-light` | Public range with lighting variation |
| `positions-light` | Extended range with lighting variation |
| `near-public-light`, `near-positions-light` | Same as the two above, limited to close-range configurations |

`--num_demos` is the maximum number of attempts, and `--min_successes` is the target number of saved demonstrations. When `--resume` continues an existing dataset, both must include the demonstrations that already exist.
