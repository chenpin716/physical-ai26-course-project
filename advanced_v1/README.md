# Advanced Level (V1) — Tableware Sorting Results

本目錄收錄期末專案 **Advanced Level（多物件杯碗分類與疊放）** 的官方閉迴路評估結果、逐桌評分紀錄、閉迴路 Rollout 影片與終局視覺拼圖。

> **說明：** 本資料夾 `advanced_v1/` 集中收錄課程專案 **Advanced Level（V1）** 的全部 **§2.2 與 §6.4** 繳交內容：模擬環境與評分（[`env/`](env/color16/README.md)）、自動收資料（[`datagen/`](datagen/)）、4 階段訓練（[`training/`](training/)）、純 RGB 閉迴路評估與固定題庫（[`eval/`](eval/README.md)）、擴充版 STAR-Gen RDF/SHACL 資料驗證與實跑結果（[`data_verification/`](data_verification/verify_report.txt)）、安裝與重現指南（[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)）、Loss 曲線圖、官方評分與純淨無遮罩 Rollout 影片。

---

## 1. 任務概覽與評測設定

- **模擬環境：** Isaac Sim 單臂 Franka Panda 餐具分類場景（桌上隨機擺放 2–16 件黑／灰碗與橘／白杯，含 1–4 層混色疊碗與隨機燈光變化）。
- **分類規則：**
  - 黑碗、灰碗分別同色疊放於 **綠籃** 對應格位（每疊最高 4 層，須穩固對齊）。
  - 橘杯、白杯分別直立放置於 **紅籃** 對應格位（不疊放、須杯底著地且直立）。
- **閉迴路控制條件：** 推論全程僅使用相機 RGB 影像與機械手臂關節狀態，不使用模擬器物件真值（ground-truth pose）；採官方終局計分器判定每件物件與整桌全清成績。

### 高階系統架構

為了讓單一 VLA 策略能在**零模擬器真值（Pure-RGB Only）**條件下穩定處理 2–16 件高密度混疊餐具，系統採 **「雙迴圈解耦架構」**：外迴圈（Stage 1–2）於每次搬運前執行全域場景理解與任務規劃；內迴圈（Stage 3–5）則由全參數微調的 **Pi0.5 VLA** 端對端負責所有接觸與搬運動作。

![System Architecture](figures/system_architecture.png)

| 階段 | 模組角色 | 核心職責與設計動機 |
|---|---|---|
| **INPUT** | **純 RGB 與關節感測** | 僅輸入高俯角前視 RGB（`480×640`）、腕部 RGB（`480×640`）與 9 維機械手臂關節／夾爪狀態，推論全程不使用模擬器物件真值座標。 |
| **STAGE 1** | **純 RGB 感知與跨次場景記憶** | 從前視 RGB 偵測可見杯子、1–4 層混色疊碗高度、顏色與傾斜口沿；並跨次維護桌面與碗色記憶，避免拆疊遮擋或重試瞬間造成下層漏看與顏色翻跳。 |
| **STAGE 2** | **風險感知相依與任務規劃** | 分析桌上物件的空間阻擋、高疊穿越風險與上下疊放相依關係，決定最安全的拆疊順序、避開鄰物的夾取方向，以及分散排列的目標籃格位（綠籃同色疊碗 ≤4 層、紅籃直立分排避免相鄰碰倒）。 |
| **STAGE 3** | **目標條件化雙視角提示** | 將選定的單一子目標投影為前視與腕部雙視角視覺引導、訓練／推論一致的純 RGB 相對目標狀態（含無飄移持物定位），並搭配 5 句固定原子指令（`Pick/Place/Stack the bowl.`、`Pick/Place the cup.`），在多達 16 件同類物件中明確消除目標歧義。 |
| **STAGE 4** | **Pi0.5 VLA 端對端動作策略** | 經修正示範與恢復加權（RECAP-style）全參數微調的 Pi0.5，以原生 8 維關節位置空間（7 軸關節目標＋夾爪）進行 50 步動作片段（action chunking）預測，完整包辦接近、夾取、提起、搬運、放置／疊放與退離籃子等全部階段。 |
| **STAGE 5** | **運動學安全保護與閉迴路復原** | 即時把關關節限位、步距與桌體／自撞安全；對齊放手節奏以消除張爪逾時，遇夾取停滯時自動重試或延後改夾其他目標，確認放手並安全退離後回到 Stage 1 重掃，循環至清空整桌。 |

### 原子子任務指令與線上因果切換機制

面對 2–16 件物件的長程操作，若只給單一全域指令（例如「整理全部餐具」），策略必須同時記憶全桌順序與計數，極易發生長程漂移。受 **SADP**（子目標感知操作）與 **$\pi_{0.5}$** 階層式子任務條件化啟發，我們將每一次單件搬運拆解為固定 **5 句原子指令詞彙**，並透過線上因果狀態切換銜接：

- **5 句固定原子指令：**
  - 放底層碗：`Pick the bowl.` → `Place the bowl.`
  - 疊放高層碗（第 2–4 層）：`Pick the bowl.` → `Stack the bowl.`
  - 放置直立杯：`Pick the cup.` → `Place the cup.`
- **線上因果切換流程（非固定步數切換）：**
  1. **夾取階段（`Pick`）：** 夾爪開啟、視覺提示鎖定目標物件，由 Pi0.5 連續執行接近、對位、閉爪與初段提起。
  2. **因果提起確認切換（`Pick` → `Place` / `Stack`）：** 僅在手臂本體感測確認穩定持物且已離桌提起後，才原子切換文字指令為 `Place` 或 `Stack`，同時把視覺提示切換至目標籃格位並清空舊動作片段（action chunk），確保新子任務即時無縫接續。
  3. **放手、退離與下一件接續：** 策略於 `Place`/`Stack` 指令下完成搬運、下降、張爪與離籃退出；確認安全退出後由外迴圈重掃桌面並直接從籃上方接續下一個 `Pick` 指令（不強迫每次退回初始點）。若夾取前逾時或空夾，則觸發安全退回與重試／延後機制。

---

## 2. 資料收集與模型訓練超參數（對齊 §6.4 報告項目）

### 資料集筆數與收集方式比例
Advanced Level 全部示範資料皆在 Isaac Sim 內以 **100% 自動化運動規劃專家＋腳本擾動／恢復收集**（`30 fps`、前視與腕部雙相機 `480×640` RGB、8 維關節動作；**0% 人工遙操作**）產生。四個漸進訓練階段累計共收集 **500 筆不重複示範（episodes）**：

| 資料批次／階段 | 收集方式與涵蓋內容 | 不重複筆數 | 佔總收集比例 | 各階段實際訓練資料量 |
|---|---|---:|---:|---|
| 第 1 批 — 基礎多物件（`dualmask-joint200`） | 自動化專家（1–16 件、混色疊碗、隨機燈光） | 200 筆 | 40.0% | Stage 1：200 筆（`413,814` 格） |
| 第 2 批 — 擾動修正示範（`target-joint307`） | 自動化專家＋腳本偏移擾動與夾取恢復 | 107 筆 | 21.4% | Stage 2：307 筆 = B1+B2（`701,446` 格） |
| 第 3 批 — 高密度多角度抓取（`v1-grip-mix`） | 自動化專家（6–16 件密集桌與多元碗緣夾角） | 98 筆 | 19.6% | Stage 3：205 筆 = B2+B3（`562,427` 格） |
| 第 4 批 — 高疊碗與 RECAP 恢復（`v1-p2-recap300`） | 自動化專家＋針對性高層疊碗與恢復示範 | 95 筆 | 19.0% | **Stage 4（最終版）：300 筆 = B2+B3+B4**（總計 `819,931` 格／計分 `728,583` 格） |
| **累計不重複總筆數** | **100% 自動化模擬專家＋恢復示範（0% 遙操作）** | **500 筆** | **100.0%** | **最終微調集：300 筆（`728,583` 計分訓練格）** |

> 最終訓練集（300 筆，`728,583` 計分格）已公開於 Hugging Face：[`wei0516/adv45-v1-p2-recap300`](https://huggingface.co/datasets/wei0516/adv45-v1-p2-recap300)（LeRobot v3.0 格式）；最終 Pi0.5 權重已公開於 [`wei0516/adv45-v1-p2-recap300-pi05-22k`](https://huggingface.co/wei0516/adv45-v1-p2-recap300-pi05-22k)（BF16 EMA，`22,000` 步）。依 5 句原子指令分布：`Pick the bowl.` `235,347` 格（32.3%）、`Place the bowl.` `36,988` 格（5.1%）、`Stack the bowl.` `137,454` 格（18.9%）、`Pick the cup.` `187,273` 格（25.7%）、`Place the cup.` `131,521` 格（18.0%）。

### 關鍵訓練超參數（Pi0.5 全參數微調）

| 項目 | 設定值（最終版 `v1-p2-recap300` 與四階段歷程） |
|---|---|
| **基礎模型與微調方式** | `Pi0.5` 全參數微調（視覺編碼器與動作專家全解凍、無 LoRA），Flow-Matching `chunk_size = 50`（10 步去噪） |
| **學習率（Learning Rate）** | **`2.5e-5` → `2.5e-6`**（Cosine 衰減，線性 Warmup：`500` 步；Stage 1 為 `1,000` 步） |
| **批次大小（Batch Size）** | **全域 `32`**（每卡 `16` × `2` GPU DDP） |
| **訓練步數（Training Steps）** | 最終階段 **`22,000` 步**（~0.97 epoch）；四階段累計 **`83,000` 步**（Stage 1 `30,000` + Stage 2 `15,000` + Stage 3 `16,000` + Stage 4 `22,000`） |
| **優化器與正則化** | `AdamW`（fused），`betas=(0.9, 0.95)`、`eps=1e-8`、`weight_decay=0.01`、`grad_clip=1.0` |
| **精度與權重平均（EMA）** | `FP32` 主權重搭配 `BF16` 混合精度計算；`EMA decay = 0.999`（1,000 步暖身），存檔為 `BF16` |
| **損失加權** | 關鍵接觸階段（align / close / lower / release）`1.5×`、3–4 層高疊碗 `1.5×`、RECAP 恢復段 `1.5×`（刻意推偏段不計入損失） |
| **訓練硬體與耗時** | Stage 1：`2× H100`（7h 13m）；Stages 2–4：`2× H200`（最終階段 `3h 30m`，最終 loss **`0.005`**） |

### 擴充版資料檢查工具與實測結果（STAR-Gen RDF/SHACL 進階擴充）

我們正式擴充課程提供的 `packages/data_verification/`，新增 **`cp:LongHorizonSubtaskAxis`（`LH-SUBTASK`）** 驗證軸（含 `ontology.ttl`、`shapes.ttl`、`coverage.py`、SPARQL 查詢 [`queries/subtask_coverage.rq`](../queries/subtask_coverage.rq) 與單元測試 [`tests/test_long_horizon_subtask_verification.py`](../tests/test_long_horizon_subtask_verification.py)，全部 **70/70** 項測試通過），並實際對最終訓練集 `adv45-v1-p2-recap300`（`300` 筆、`819,931` 總影格、`728,583` 計分影格）執行 [`data_verification/long_horizon_subtask.ttl`](data_verification/long_horizon_subtask.ttl) 驗證：

- **驗證結論：** **PASSED（10/10 項規格全數達標，0 項 SHACL 違規，0 項錯誤）**
  - **5 句原子指令**：每句皆涵蓋 `296–298 / 300` 桌，全部超越最低桌數與影格門檻。
  - **1–4 層疊碗覆蓋（`subtask.level = 0..3`）**：Layer 1 (`300` 桌)、Layer 2 (`296` 桌)、Layer 3 (`287` 桌)、Layer 4 (`249` 桌) 全數達標。
  - **關鍵接觸階段與 RECAP 恢復**：關鍵接觸階段（align/close/lower/release）`327,797` 格（45.0%）、恢復段 `133,560` 格（18.3%），皆涵蓋 `300/300` 桌。
- 完整驗證紀錄見 [`data_verification/verify_report.txt`](data_verification/verify_report.txt)、[`verify_report.json`](data_verification/verify_report.json) 與 [`sparql_subtask_coverage.txt`](data_verification/sparql_subtask_coverage.txt)。
- 安裝步驟、固定隨機種子與題庫切分、端對端重現步驟清單見 **[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)**。

![Extended Data Verification Coverage](figures/data_verification_coverage.png)

### 訓練 Loss 曲線圖

![Training Loss Curves](figures/training_loss_curves.png)

---

## 3. 官方評估成績總覽

| 評測組別 | 桌數 | 官方放對件數（物件成功率） | 官方整桌全清率 | 放錯籃數 |
|---|---:|---:|---:|---:|
| **多物件 40 桌（`multi40`，最新版）** | **40** | **330 / 336（98.2%）** | **36 / 40（90.0%）** | **0** |
| 單件 16 桌（`single16`，最新版） | 16 | 15 / 16（93.8%）\* | 15 / 16（93.8%）\* | 0 |
| *對照：前一版基準（`multi40`）* | *40* | *314 / 336（93.5%）* | *28 / 40（70.0%）* | *0* |

> \* `single16` 中 15/15 啟動桌達 **100.0% 零重試全清**；僅 `S05` 1 桌於初始掃描未檢出目標（0 動作步）。
> - **品類官方表現（40 桌合計）：** **杯子 168 / 168（100.0%，零倒杯、零撞杯）**、**碗 162 / 168（96.4%）**；放手逾時次數降為 **0**（前一版 12 次）。
> - **與前一版對比進步：** 40 桌放對數 **+16 件**（失分 22 → 6，降幅 **73%**）、整桌全清 **+8 桌**（70.0% → **90.0%**，未全清桌數 12 → 4，降幅 **67%**）。
> - **官方成績與控制器內部確認分開報告：** 40 桌控制器皆以 `complete` 結束（內部驗證 332/336，總動作 77,070 步）；一切成績以上表官方終局計分器為準。

### 依桌面物件數量拆解（40 桌合計）

| 每桌物件數 | 桌數 | 官方放對件數（物件成功率） | 官方整桌全清率 | 較前一版全清率變化 |
|---:|---:|---:|---:|---:|
| 2 件 | 8 | 16 / 16（**100.0%**） | 8 / 8（**100.0%**） | 持平（100%） |
| 4 件 | 8 | 32 / 32（**100.0%**） | 8 / 8（**100.0%**） | +12.5 pp（7/8 → 8/8） |
| 8 件 | 8 | 64 / 64（**100.0%**） | 8 / 8（**100.0%**） | **+37.5 pp**（5/8 → 8/8） |
| 12 件 | 8 | 92 / 96（95.8%） | 6 / 8（75.0%） | +12.5 pp（5/8 → 6/8） |
| 16 件 | 8 | 126 / 128（**98.4%**） | 6 / 8（**75.0%**） | **+37.5 pp**（3/8 → 6/8） |

- 完整逐桌官方評分 JSON 見 [`scores/summary.json`](scores/summary.json) 及 [`scores/multi40/`](scores/multi40/)、[`scores/single16/`](scores/single16/)。
- **英文報告初稿（對齊課程專案 §6.4 格式，含高階架構與實驗設定摘要）：** 見 [`REPORT_SECTION_6_4_DRAFT.md`](REPORT_SECTION_6_4_DRAFT.md)。

---

## 4. 視覺成果（Rollout 影片與終局畫面拼圖）

### 閉迴路 Rollout 影片（純淨無遮罩前視角＋腕部視角）

- 4 件桌全清示範（4/4）：[`videos/rollout_4obj_full_clear.mp4`](videos/rollout_4obj_full_clear.mp4)
- 8 件桌全清示範（8/8）：[`videos/rollout_8obj_full_clear.mp4`](videos/rollout_8obj_full_clear.mp4)
- 12 件桌全清示範（12/12）：[`videos/rollout_12obj_full_clear.mp4`](videos/rollout_12obj_full_clear.mp4)
- 16 件桌全清示範（16/16）：[`videos/rollout_16obj_full_clear.mp4`](videos/rollout_16obj_full_clear.mp4)

### 代表性高密度全清桌（初始桌面 vs. 終局對照：4 桌 16 件全清）

![Before and after full-clear comparison](figures/before_after_full_clear.png)

### 全部 4 桌未全清案例（初始桌面 vs. 終局對照）

完整列出 40 桌中僅存的 4 個未全清案例：`T04`（11/12）、`T05`（15/16）、`T20`（15/16）各為綠籃內 1 隻上層碗微斜（桌面全清空、杯子全數合格），以及 `T34`（9/12）桌上 1 疊 3 碗於夾取階段側倒於桌面。

![Failure cases before and after](figures/failure_cases_comparison.png)

### 多物件 40 桌初始桌面總覽（`T01–T40`）

![multi40 initial frames](figures/multi40_initial_frames.png)

### 多物件 40 桌終局總覽（`multi40`：330/336，36/40 全清）

![multi40 final frames](figures/multi40_final_frames.png)

### 單件 16 桌終局總覽（`single16`：15/16，已啟動桌 15/15 全清）

![single16 final frames](figures/single16_final_frames.png)

---

## 5. 剩餘失分型態與後續改進方向（摘要）

40 桌共 336 件物件中僅失分 **6 件（1.8%）**，且 **放錯籃為 0、所有 168 隻杯子 100% 合格、2/4/8 件桌 24/24 全數全清**；剩餘失分高度集中於兩類細微物理邊界：

- **高層疊碗放手微斜（3 件，`T04`、`T05`、`T20`）：** 三桌皆完整清空桌面且所有杯子直立，僅各有 1 隻上層碗落在同色碗疊緣上微傾（`upright = 0.70–0.88`）。
- **桌上混疊碗抓取側倒（3 件，`T34`）：** 1 疊 3 碗在夾取瞬間因接觸側倒於桌面而無法後續拾起。

後續工作將以此已達 98.2%／90.0% 全清的 V1 閉迴路架構與策略權重為基礎，進一步擴展至更複雜的長程桌面整理任務（V2：廚餘傾倒、餐具與餐盤分類）及實機（TM7S）遷移驗證。

---

## 6. 檔案結構

```text
advanced_v1/
├── README.md                          # 本成果報告（繁體中文總覽）
├── REPORT_SECTION_6_4_DRAFT.md        # 英文報告初稿（對齊 §6.4 架構、資料、超參數與實驗設定）
├── REPRODUCIBILITY.md                 # 安裝步驟、固定種子／題庫切分、端對端重現步驟清單（§2.2）
├── env_setup.sh                       # 一鍵設定 PYTHONPATH 的可攜式環境腳本
├── env/                               # 模擬環境與官方終局計分器
│   ├── color16/                       #   Isaac Lab color16 場景、雙視角 Dynamic Mask、安全控制（tests/ 在內）
│   ├── evaluate_color16.py            #   獨立官方終局評分器
│   └── run_eval_color16.sh
├── datagen/                           # 自動化模擬專家收資料與 LeRobot v3 合併腳本
├── training/                          # 4 階段 Pi0.5 全參數訓練程式（含 4 支 trainer + 4 支 .sbatch，累計 83k 步）
├── eval/                              # 純 RGB 閉迴路評估（SAM 3.1 / DP / SADP / 記憶）＋ panels/ 固定題庫
├── lib/                               # 全部可執行相依模組（camera/hybrid/connected/refine/dense/scale/scripts 等，0 缺漏）
├── data_verification/                 # 進階資料驗證規格檔（.ttl）與實跑報告（JSON / TXT / SPARQL）
├── figures/                           # 架構圖、Loss 曲線、資料驗證涵蓋率圖、40 桌與失分案例拼圖
├── videos/                            # 4 / 8 / 12 / 16 件桌全清示範影片（純淨無遮罩）
└── scores/                            # 官方 40 桌＋單件 16 桌原始評分 JSON
```

---

## 7. 參考文獻（References）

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
