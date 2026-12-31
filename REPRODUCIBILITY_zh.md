# 可重現性清單

**繁體中文** | [English](REPRODUCIBILITY.md)

本文件列出重現最終模型 ACT-V6 及其評估結果所需的環境、資料、指令與種子。研究方法、名詞定義與結果分析見 [README_zh.md](README_zh.md)。

依所需資源，重現工作分為五個層級，可各自獨立執行：

| 層級 | 內容 | 所需資源 | 約略時間 | 章節 |
|---:|---|---|---|---|
| 1 | 由評估紀錄重新計算所有統計量 | CPU | 1 秒 | [第 3 節](#3-重新計算統計量) |
| 2 | 重新評估最終模型 | GPU、模擬器 | 每 50 回合 12 分鐘 | [第 4 節](#4-重新評估最終模型) |
| 3 | 重新驗證資料品質 | CPU | 數分鐘 | [第 5 節](#5-重新驗證資料品質) |
| 4 | 重新訓練模型 | GPU | 3.6 小時 | [第 6 節](#6-重新訓練模型) |
| 5 | 以相同設定蒐集新資料 | GPU、模擬器 | 每 100 筆約 2 小時 | [第 7 節](#7-蒐集新資料) |

時間以第 1 節所列的工作站量測。

## 1. 執行環境

| 項目 | 規格或版本 |
|---|---|
| 作業系統 | Ubuntu 22.04.4 LTS |
| CPU、記憶體 | Intel Core i7-13700、32 GB |
| GPU | NVIDIA RTX 4080（16 GB），驅動程式 575.64.03 |
| 資料蒐集與評估（`.venv-sim`） | Isaac Sim 5.1.0、Isaac Lab 2.3.2（submodule `4df6560`）、LeIsaac 0.4.0、PyTorch 2.7.0+cu128 |
| 資料驗證與訓練（`.venv`） | Python 3.11.18、LeRobot 0.4.4、PyTorch 2.7.0+cu126 |
| 課程框架 | 以課程 repository 的 commit `60e3e6e` 為基礎修改；`eval/` 未經修改 |

安裝步驟與課程框架相同，見 [Getting Started](docs/getting_started.md)。以下指令皆於專案根目錄執行。

## 2. 資料集與模型

### 2.1 版本

| Hugging Face repository | 類型 | commit |
|---|---|---|
| `chenpin716/act-cutlery-v6` | 模型 | `cf1c79848b5ed64031b4c465a8392196266e296f` |
| `chenpin716/cutlery-v6` | 資料集 | `ddf277f26e8f8a086714f4888003a397250fa848` |
| `chenpin716/cutlery-v3` | 資料集 | `804a5fcaf3263d12a79d53942bf1c931a39a59eb` |
| `chenpin716/cutlery-v2` | 資料集 | `3e15c80710e3dd9043d57ac255ba63536af757e8` |
| `chenpin716/cutlery-v1` | 資料集 | `ce404f3aeaf884c75369be1118a1c16ca415aabc` |

### 2.2 下載與查核

```bash
.venv/bin/hf download chenpin716/act-cutlery-v6 --revision cf1c79848b5ed64031b4c465a8392196266e296f \
  --local-dir checkpoints/act-cutlery-v6
.venv/bin/hf download chenpin716/cutlery-v6 --repo-type dataset --revision ddf277f26e8f8a086714f4888003a397250fa848 \
  --local-dir datasets/local/cutlery-v6
sha256sum checkpoints/act-cutlery-v6/model.safetensors eval/cutlery_arrangement_eval.py report/selfmade_eval/*.py
```

| 檔案 | SHA-256 |
|---|---|
| `checkpoints/act-cutlery-v6/model.safetensors` | `80b3331d258db5e92887ff27df11f394c036a685c20018f5a1ab16cbf4b3a190` |
| `eval/cutlery_arrangement_eval.py` | `2c2ad6fb6992191412cba1bcb79f7595c2c5705fd716261453fa216f7d160664` |
| `report/selfmade_eval/cutlery_wide_eval.py` | `031a6aef43c0bd80746179a6c4f8463fbf7149191840f128427ad454e55ab975` |
| `report/selfmade_eval/cutlery_near_eval.py` | `c3b5149a19133591a97030ca1e3b7f6123f6a6e32ff61992355a37978b77593e` |

三個評估檔的雜湊值與各評估紀錄首行的 `eval_sha256` 一致。

### 2.3 資料集的蒐集設定

| 資料集 | 筆數 | 取得方式 | `--cutlery_profile` 與 `--seed` |
|---|---:|---|---|
| V1 | 100 | `cutlery-v1` | `baseline`；未指定種子 |
| V2 | 100 | `cutlery-v2` | `positions-light`，173 |
| V3 | 200 | `cutlery-v3` | `positions-light`，301（100 筆）；`public-light`，302（100 筆） |
| V4 | 200 | `cutlery-v6` 的第 0～199 筆 | `public-light`，401～404（各 50 筆） |
| V5 | 300 | `cutlery-v6` 的第 0～299 筆 | V4，另加 `positions-light`，501、502（各 50 筆） |
| **V6** | **400** | **`cutlery-v6`** | V5，另加 `near-public-light`，701、702（各 35 筆）；`near-positions-light`，703（30 筆） |

- V4 與 V5 分別為 V6 的前 200 筆與前 300 筆，故未另行上傳。
- 示範策略歷經三次修改，repository 僅保留最終版本。因此，以現行程式重新蒐集無法得到相同的 V1～V5；**重現訓練結果時，請下載已公開的資料集**。

### 2.4 訓練使用的示範

| 資料集 | 使用筆數 | 示範編號 | 排除原因 |
|---|---:|---|---|
| V1～V4 | 全部 | – | – |
| V5 | 298 | [v5_train_episodes.json](report/repro/v5_train_episodes.json) | 2 筆的盤子於執行中被推動 |
| V6 | 366 | [v6_train_episodes.json](report/repro/v6_train_episodes.json) | 31 筆的叉子夾取點與修改 C 相差超過 1 cm；3 筆的盤子於執行中被推動 |

## 3. 重新計算統計量

```bash
.venv/bin/python report/compute_statistics.py
```

此程式僅讀取 [report/repro/](report/repro/) 的資料表，輸出 README 引用的成功率、信賴區間、成對檢定、失敗分類、涵蓋格數與狀態機實驗結果，並更新 [results.tsv](report/repro/results.tsv)。

| 資料表 | 列數 | 內容 |
|---|---:|---|
| [results.tsv](report/repro/results.tsv) | 13 | 各模型於各評估的成功回合數、成功率與 95% 信賴區間 |
| [episode_outcomes.tsv](report/repro/episode_outcomes.tsv) | 1,200 | 24 份評估紀錄的逐回合結果與軌跡指標 |
| [initial_conditions.tsv](report/repro/initial_conditions.tsv) | 800 | 每筆示範的初始位置、光照、指稱用語與釋放高度 |
| [state_machine_trials.tsv](report/repro/state_machine_trials.tsv) | 5,900 | 示範策略修改前後的狀態機單次結果 |
| [training_loss.tsv](report/repro/training_loss.tsv) | 4,900 | 七個模型的訓練損失，每 100 步一筆 |

位置與高度的單位為公分，水平座標以盤子中心的初始位置為原點；`episode` 與 `trial` 自 0 起算。`episode_outcomes.tsv` 的主要欄位如下：

| 欄位 | 定義 |
|---|---|
| `test` | 評估類型：`public`（公開）、`extended`（擴展範圍）、`close`（近距離） |
| `knife_lift`、`fork_lift` | 餐具於第 1 秒之後的最大上升高度 |
| `knife_height_13s` | 第 13 秒時餐刀相對於第 1 秒的高度差 |
| `fork_rest_height` | 第 1 秒時叉子原點相對於盤子原點的高度；平放桌面時為 −0.37 |
| `first_grasp_height`、`first_grasp_dx` | 首次閉合夾爪時，兩指中點相對於叉子初始位置的高度與橫向偏差（僅先夾取叉子的 ACT-V4～ACT-V6） |
| `fork_shift_before_grasp` | 首次閉合夾爪時，叉子已產生的位移 |
| `fork_release_height`、`fork_release_dx` | 釋放叉子時高於最終高度的距離，以及落下過程的橫向位移 |
| `plate_shift`、`plate_dx`、`plate_dy` | 回合結束時盤子的位移 |
| `plate_move_delay_s` | 首次閉合夾爪至盤子位移超過 1 cm 的時間（秒） |
| `gripper_closed_end` | 回合結束時的夾爪指令：1 為閉合，0 為開啟 |
| `fork_end_x`、`fork_end_y`、`knife_end_x`、`knife_end_y` | 回合結束時，餐具相對於盤子當下位置的位移 |

DP-V1 的評估未記錄軌跡，故軌跡指標留白。上述資料表由 [export_records.py](report/export_records.py) 自原始軌跡匯出；原始軌跡檔案過大，未收錄於 repository。統計圖可由 [make_readme_figs.py](report/make_readme_figs.py) 重新繪製，其中部分圖需要本機資料集與驗證結果，詳見該檔說明。

## 4. 重新評估最終模型

```bash
source scripts/sim_env.sh
for seed in 42 43 44 45 46 47; do
  python scripts/rollout.py --task=eval/cutlery_arrangement_eval.py --policy_type=lerobot-act \
    --policy_checkpoint_path=checkpoints/act-cutlery-v6 \
    --device=cuda --enable_cameras --headless --eval_rounds=50 --num_envs=4 --seed=$seed
done
```

`--num_envs` 須維持為 4，否則相同種子對應的初始條件將不同。執行自訂評估時，將 `--task` 改為 `report/selfmade_eval/cutlery_wide_eval.py`（擴展範圍）或 `report/selfmade_eval/cutlery_near_eval.py`（近距離），種子使用 42。

| 評估 | 種子 | 預期成功回合數 |
|---|---|---|
| 公開 | 42、43、44、45、46、47 | 49、49、49、50、50、49（各 50 回合），合計 296/300 |
| 擴展範圍（自訂） | 42 | 49/50 |
| 近距離（自訂） | 42 | 49/50 |

模擬與推論並非完全確定性，重複執行時可能有 1～2 回合的差異。2026 年 12 月 30 日自 Hugging Face 重新下載模型，並以種子 42 重新評估，結果同為 49/50，惟失敗回合不同：正式評估為 `episode` = 1，重新評估為 `episode` = 45。

## 5. 重新驗證資料品質

```bash
.venv/bin/python scripts/store.py ingest --dataset datasets/local/cutlery-v6
.venv/bin/python scripts/store.py verify --store stores/cutlery-v6 --spec my_specs/cutlery_arrangement/*.ttl
```

預期結果：叉子位置、餐刀位置與光照條件皆為 9/9 格達標；名稱指稱 393 筆，符合要求；顏色指稱 7 筆，未達要求的 10 筆。

## 6. 重新訓練模型

```bash
ACCELERATE_MIXED_PRECISION=bf16 .venv/bin/lerobot-train \
  --dataset.repo_id=local/cutlery-v6 --dataset.root=datasets/local/cutlery-v6 \
  --dataset.episodes="$(cat report/repro/v6_train_episodes.json)" \
  --policy.type=act --policy.chunk_size=100 --policy.n_action_steps=100 \
  --policy.device=cuda --policy.push_to_hub=false \
  --output_dir=outputs/train/cutlery-v6-act-80000 --wandb.enable=false \
  --steps=80000 --batch_size=16 --num_workers=6 --log_freq=100 --eval_freq=0 --save_freq=10000 --seed=42
```

固定採用最後一個 checkpoint（第 80,000 步），未依評估結果挑選。其他模型的設定差異如下：

| 模型 | 與上述指令的差異 |
|---|---|
| ACT-V5 | 資料集改為 V5（`cutlery-v6` 的第 0～299 筆），`--dataset.episodes` 改用 `v5_train_episodes.json` |
| ACT-V4 | 資料集改為 V4（`cutlery-v6` 的第 0～199 筆），並移除 `--dataset.episodes` |
| ACT-V3 | 資料集改為 `cutlery-v3`，並移除 `--dataset.episodes` |
| DP-V1、DP-V2、DP-V3 | 資料集改為 `cutlery-v1`、`cutlery-v2`、`cutlery-v3`；`--policy.type=diffusion`、`--batch_size=8`、`--num_workers=4`；步數分別為 50,000、20,000、100,000；移除 `--dataset.episodes`、`--policy.chunk_size` 與 `--policy.n_action_steps`；未使用混合精度 |

LeRobot 的正規化參數取自整個資料集，不受 `--dataset.episodes` 影響。本研究的 ACT-V4 與 ACT-V5 以獨立的資料集訓練，其狀態與動作的標準差與 V6 分別相差至多約 10% 與 5%。如需相同的正規化參數，須先以 `lerobot-edit-dataset` 的 `split` 操作自 `cutlery-v6` 分割出對應的示範，而非僅以 `--dataset.episodes` 選取。

GPU 運算並非完全確定性，且本研究未量化訓練隨機性，因此重新訓練所得的模型不保證具有相同的成功率。

## 7. 蒐集新資料

以下為 V6 最後一批示範的蒐集指令；其餘批次僅 `--cutlery_profile`、`--seed` 與筆數不同。

```bash
source scripts/sim_env.sh
python scripts/datagen/generate.py --task HCIS-CutleryArrangement-SingleArm-v0 \
  --num_envs 4 --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id local/cutlery-new \
  --cutlery_profile near-positions-light --seed 703 --num_demos 90 --min_successes 30
```

| `--cutlery_profile` | 初始條件 |
|---|---|
| `baseline` | 課程預設範圍 |
| `public-light` | 公開範圍，含光照變化 |
| `positions-light` | 擴展範圍，含光照變化 |
| `near-public-light`、`near-positions-light` | 分別同上兩項，另限制為近距離配置 |

`--num_demos` 為嘗試次數上限，`--min_successes` 為目標保存筆數。以 `--resume` 接續既有資料集時，兩者皆須計入既有的筆數。
