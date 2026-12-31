# Robot Learning from Evaluation Feedback

> ### Advanced Level (V1) — Multi-Object Tableware Sorting & Stacking (`advanced-v1-submit`)
> **Official 40-Table Benchmark (`multi40`):** **330 / 336 objects (98.2%)**, **36 / 40 full-table clear (90.0%)**, **0 wrong basket**, **168 / 168 cups (100%)**.
> **Public Hugging Face Dataset (LeRobot v3.0):** [`wei0516/adv45-v1-p2-recap300`](https://huggingface.co/datasets/wei0516/adv45-v1-p2-recap300) (`300` episodes, `819,931` frames).
> **Public Hugging Face Model Checkpoint (Pi0.5 BF16 EMA):** [`wei0516/adv45-v1-p2-recap300-pi05-22k`](https://huggingface.co/wei0516/adv45-v1-p2-recap300-pi05-22k) (`22,000` final-stage / `83,000` cumulative steps).
>
> All Advanced Level deliverables are organized under the single top-level folder **[`advanced_v1/`](advanced_v1/README.md)**:
>
> | Folder / File | Contents |
> |---|---|
> | [`advanced_v1/README.md`](advanced_v1/README.md) | 中文總覽：架構、40 桌官方成績、§6.4 訓練超參數與 Loss 曲線、Rollout 影片 |
> | [`advanced_v1/REPORT_SECTION_6_4_DRAFT.md`](advanced_v1/REPORT_SECTION_6_4_DRAFT.md) | 英文 §6.4 報告初稿（含資料集統計、超參數表、Loss 曲線與驗證結果） |
> | [`advanced_v1/REPRODUCIBILITY.md`](advanced_v1/REPRODUCIBILITY.md) | §2.2 安裝步驟、固定隨機種子／題庫切分、端對端重現清單 |
> | [`advanced_v1/env/`](advanced_v1/env/color16/README.md) | Isaac Lab `color16` 模擬環境、雙視角 Dynamic Mask 與官方終局計分器 (`evaluate_color16.py`) |
> | [`advanced_v1/datagen/`](advanced_v1/datagen/) | 自動化專家資料收集與 LeRobot v3 合併腳本 |
> | [`advanced_v1/training/`](advanced_v1/training/) | 4 階段 Pi0.5 全參數訓練程式與 Slurm 腳本（累計 83,000 步） |
> | [`advanced_v1/eval/`](advanced_v1/eval/README.md) | 純 RGB 閉迴路評估與控制（SAM 3.1 / DP / SADP / 記憶）＋固定 40+16 桌題庫 (`panels/`) |
> | [`advanced_v1/data_verification/`](advanced_v1/data_verification/verify_report.txt) | 進階資料驗證規格檔與實跑結果（擴充 `packages/data_verification/` 新增 `LH-SUBTASK` 軸，**70/70 測試通過**、**10/10 達標**） |
> | [`advanced_v1/figures/`](advanced_v1/figures/) · [`videos/`](advanced_v1/videos/) · [`scores/`](advanced_v1/scores/) | 架構圖、Loss／驗證圖、4/8/12/16 件純淨無遮罩 Rollout 影片與官方逐桌 JSON 評分 |

---

This repository provides a simulation-based learning framework for robot manipulation, covering three pick-and-place tasks. It includes tools for recording demonstrations in Isaac Lab using a provided state machine or keyboard teleoperation, verifying collected datasets, training imitation-learning policies with LeRobot, and evaluating trained policies using a provided rollout script.

> **Platform:** Linux with an NVIDIA GPU. Simulation runs on the host in the
> simulator environment (`make install-sim`, `make launch-sim`), or optionally
> in a Docker container; training and data verification run in the general
> environment.

**Start here: [Getting Started](docs/getting_started.md).** It walks through
the whole pipeline (setup, recording, verification, training, evaluation, and
diagnosis) and links to the detailed guides below.

## Python environments

Two [uv](https://docs.astral.sh/uv/) environments are kept separate, because
Isaac Sim needs older packages (NumPy 1.26, PyTorch 2.7) than training does.

| | General environment | Simulator environment |
|---|---|---|
| Folder | `.venv` | `.venv-sim` (or the Isaac Lab container) |
| Created by | `make install-gen` | `make install-sim` |
| Activated by | `make launch-gen` (a new shell; `exit` leaves it), or `source .venv/bin/activate` | `make launch-sim` (a new shell; `exit` leaves it), or `source scripts/sim_env.sh` |
| Prompt starts with | `general` | `simulator` |
| Used for | `lerobot-train`, `lerobot-dataset-viz`, `scripts/store.py`, `hf`, `make test` | `scripts/datagen/generate.py`, `scripts/teleop.py`, `scripts/rollout.py`: everything that starts Isaac Sim |

`uv run` inside the simulator shell still uses the general environment, and
prints a harmless `VIRTUAL_ENV ... does not match` warning. Setup is described
in [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine).

## Pipeline

| Step | Runs in | Guide |
|---|---|---|
| 0. Set up the machine | General and simulator environment | [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine) |
| 1. Choose a task | – | [Getting Started §4](docs/getting_started.md#4-step-1-choose-a-task) |
| 2. Record demonstrations | Simulator environment | [Data Collection](docs/data_collection.md) |
| 3. Inspect and verify the dataset | General environment | [Dataset Visualizer](docs/lerobot_dataset_visualizer.md), [Data Verification](docs/data_verification.md) |
| 4. Train a policy | General environment | [LeRobot Training](docs/lerobot_training.md) |
| 5. Evaluate the policy | Simulator environment | [Rollout](docs/rollout.md) |
| 6. Diagnose and iterate | General environment | [Getting Started §9](docs/getting_started.md#9-step-6-diagnose-and-iterate) |

## Documentation

| Document | Content |
|---|---|
| [Getting Started](docs/getting_started.md) | End-to-end walkthrough, key terms, setup, repository layout |
| [Data Collection](docs/data_collection.md) | State machine, keyboard teleoperation, adjustable settings, recorder |
| [LeRobot Dataset Visualizer](docs/lerobot_dataset_visualizer.md) | Inspecting recorded episodes |
| [Data Verification](docs/data_verification.md) | The verification store and the three generalization axes: writing specs, verifying, comparing rollouts, querying with SPARQL |
| [Object Poses: Object Position](docs/object_pose.md) | Axis Object Poses: where the objects start |
| [Image Augmentations: Lighting](docs/image_augmentation.md) | Axis Image Augmentations: light intensity and color temperature |
| [Object Properties: Referencing Objects by Color](docs/object_property.md) | Axis Object Properties: how the task text names the objects |
| [LeRobot Training](docs/lerobot_training.md) | Training flags, multi-GPU, checkpoint layout |
| [Rollout](docs/rollout.md) | Rollout flags, eval files, policy input and output contract |
| [Adding a New Task](docs/adding_new_task.md) | Writing and registering a self-defined task |

## License

MIT — see [LICENSE](LICENSE).
