# Robot Learning from Evaluation Feedback

> ### Advanced Level (V1) — Multi-Object Tableware Sorting & Stacking (`advanced-v1-submit`)
> **Official 40-Table Benchmark (`multi40`):** **330 / 336 objects (98.2%)**, **36 / 40 full-table clear (90.0%)**, **0 wrong basket**, **168 / 168 cups (100%)**.
>
> | Quick Entry | Path | Contents |
> |---|---|---|
> | **Results & Summary (中文)** | [`results/advanced_v1/README.md`](results/advanced_v1/README.md) | 40-table official scores, architecture, training hyperparameters, loss curves, clean rollout videos |
> | **§6.4 English Report Draft** | [`results/advanced_v1/REPORT_SECTION_6_4_DRAFT.md`](results/advanced_v1/REPORT_SECTION_6_4_DRAFT.md) | Copy-pasteable English report sections aligned with Course Specification §6.4 |
> | **§2.2 Setup & Reproducibility** | [`results/advanced_v1/REPRODUCIBILITY.md`](results/advanced_v1/REPRODUCIBILITY.md) | Installation, fixed seeds/panels, train–eval split, end-to-end checklist |
> | **Simulation Env & Core** | [`color16/`](color16/README.md) | Isaac Lab `color16` scene, layout generator, dual-view mask, safety guards (`tests/` inside) |
> | **Datagen / Training / Scorer** | [`scripts/advanced_v1/`](scripts/advanced_v1/README.md) | `datagen/`, `training/` (4-stage Pi0.5 `83k` steps), `eval/` (`evaluate_color16.py`) |
> | **Closed-Loop Eval & Panels** | [`eval/advanced_v1/`](eval/advanced_v1/README.md) | Pure-RGB closed-loop controller (`eval_adv45_joint.py`) & fixed 40+16 table panels |
> | **Extended Data Verification** | [`packages/data_verification/`](packages/data_verification/src/data_verification/axes/long_horizon_subtask/), [`my_specs/tableware_sorting_v1/`](my_specs/tableware_sorting_v1/long_horizon_subtask.ttl), [`results/advanced_v1/data_verification/`](results/advanced_v1/data_verification/verify_report.txt) | New `LH-SUBTASK` STAR-Gen RDF/SHACL axis (**70/70 tests pass**, **10/10 dataset checks PASSED**) |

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
