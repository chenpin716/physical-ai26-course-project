# Advanced Level (V1) — Tableware Sorting Results

本目錄收錄期末專案 **Advanced Level（多物件杯碗分類與疊放）** 的官方閉迴路評估結果、逐桌評分紀錄、閉迴路 Rollout 影片與終局視覺拼圖。

> **說明：** 本次上傳至小組倉庫的內容聚焦於 **官方評估結果、系統高階架構與視覺佐證**；核心感知、規劃、資料生成與模型訓練細節保留於本機開發環境，未隨本分支公開。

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
| **STAGE 1** | **純 RGB 感知與跨次場景記憶** | 從前視 RGB 偵測可見杯子、1–4 層混色疊碗高度、顏色與傾斜口沿；並跨次記錄桌面物件狀態，避免拆疊瞬間因遮擋漏看下層碗。 |
| **STAGE 2** | **高階相依關係與任務規劃** | 分析桌上物件的空間阻擋與上下疊放相依關係，決定最安全的拆疊與清理順序、避開鄰物的夾取方向，以及目標籃格位分配（綠籃同色疊碗 ≤4 層、紅籃直立分排）。 |
| **STAGE 3** | **目標條件化雙視角提示** | 將選定的單一子目標投影為前視與腕部雙視角視覺引導、精簡純 RGB 相對目標狀態，並搭配 5 句固定原子指令（`Pick/Place/Stack the bowl.`、`Pick/Place the cup.`），在多達 16 件同類物件中明確消除目標歧義。 |
| **STAGE 4** | **Pi0.5 VLA 端對端動作策略** | 全參數微調的 Pi0.5 以原生 8 維關節位置空間（7 軸關節目標＋夾爪）進行 50 步動作片段（action chunking）預測，完整包辦接近、夾取、提起、搬運、放置／疊放與退離籃子等全部階段。 |
| **STAGE 5** | **運動學安全保護與閉迴路復原** | 即時把關關節限位、步距與桌體／自撞安全；遇夾取停滯時自動重試或延後改夾其他目標，確認放手並安全退離後回到 Stage 1 重掃，循環至清空整桌。 |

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

## 2. 官方評估成績總覽

| 評測組別 | 桌數 | 官方放對件數（物件成功率） | 官方整桌全清率 | 放錯籃數 |
|---|---:|---:|---:|---:|
| **多物件 40 桌（`multi40`）** | **40** | **314 / 336（93.5%）** | **28 / 40（70.0%）** | **0** |
| 單件 16 桌（`single16`） | 16 | 16 / 16（**100.0%**） | 16 / 16（**100.0%**） | 0 |

### 依桌面物件數量拆解（40 桌合計）

| 每桌物件數 | 桌數 | 官方放對件數（物件成功率） | 官方整桌全清率 |
|---:|---:|---:|---:|
| 2 件 | 8 | 16 / 16（100.0%） | 8 / 8（100.0%） |
| 4 件 | 8 | 31 / 32（96.9%） | 7 / 8（87.5%） |
| 8 件 | 8 | 60 / 64（93.8%） | 5 / 8（62.5%） |
| 12 件 | 8 | 91 / 96（94.8%） | 5 / 8（62.5%） |
| 16 件 | 8 | 116 / 128（90.6%） | 3 / 8（37.5%） |

- 完整逐桌官方評分 JSON 見 [`scores/summary.json`](scores/summary.json) 及 [`scores/multi40/`](scores/multi40/)、[`scores/single16/`](scores/single16/)。
- **英文報告初稿（對齊課程專案 §6.4 格式，含高階架構與實驗設定摘要）：** 見 [`REPORT_SECTION_6_4_DRAFT.md`](REPORT_SECTION_6_4_DRAFT.md)。

---

## 3. 視覺成果（Rollout 影片與終局畫面拼圖）

### 閉迴路 Rollout 影片（前視角＋腕部視角）

- 4 件桌全清示範（`Table 02`, 4/4）：[`videos/rollout_4obj_full_clear.mp4`](videos/rollout_4obj_full_clear.mp4)
- 8 件桌全清示範（`Table 03`, 8/8）：[`videos/rollout_8obj_full_clear.mp4`](videos/rollout_8obj_full_clear.mp4)
- 12 件桌全清示範（`Table 04`, 12/12）：[`videos/rollout_12obj_full_clear.mp4`](videos/rollout_12obj_full_clear.mp4)

### 代表性高密度全清桌（初始桌面 vs. 終局對照：12 件與 16 件全清）

![Before and after full-clear comparison](figures/before_after_full_clear.png)

### 代表性失敗案例（初始桌面 vs. 終局對照）

涵蓋主要失分型態：紅籃杯子傾倒（`T15`）、高層疊碗滑落（`T19`）、混疊碗顏色誤判（`T34`）、搬運擦撞 4 層碗堆（`T40`）與末格受阻／碗疊傾斜（`T05`）。

![Failure cases before and after](figures/failure_cases_comparison.png)

### 多物件 40 桌初始桌面總覽（`T01–T40`）

![multi40 initial frames](figures/multi40_initial_frames.png)

### 多物件 40 桌終局總覽（`multi40`：314/336，28/40 全清）

![multi40 final frames](figures/multi40_final_frames.png)

### 單件 16 桌終局總覽（`single16`：16/16 全清）

![single16 final frames](figures/single16_final_frames.png)

---

## 4. 剩餘失分型態與後續改進方向（摘要）

40 桌共 336 件物件中失分 22 件（0 件放錯籃），主要集中於高密度 8–16 件長程桌面：

- **高密度放置精度（杯子相鄰碰撞傾倒、高層疊碗歪滑）：** 11 件
- **長程搬運碰撞與空間限制（飛越 4 層碗堆掃倒、極密格位路徑受阻）：** 5 件
- **視覺顏色混淆與逾時恢復邊界案例：** 6 件

後續若持續推進 40 桌整桌全清率，主要方向為提升低處微調放置精度、高層疊碗對齊穩定性與高密度桌面長程避障。

---

## 5. 檔案結構

```text
results/advanced_v1/
├── README.md                          # 本成果報告（繁體中文）
├── REPORT_SECTION_6_4_DRAFT.md        # 英文報告初稿（對齊 §6.4 架構與實驗設定）
├── videos/
│   ├── rollout_4obj_full_clear.mp4    # 4 件桌閉迴路全清示範影片
│   ├── rollout_8obj_full_clear.mp4    # 8 件桌閉迴路全清示範影片
│   └── rollout_12obj_full_clear.mp4   # 12 件桌閉迴路全清示範影片
├── figures/
│   ├── system_architecture.png        # 高階閉迴路系統架構圖（五階段雙迴圈）
│   ├── before_after_full_clear.png    # 4 桌 12–16 件全清（初始 vs. 終局對照）
│   ├── failure_cases_comparison.png   # 5 類代表性失敗案例（初始 vs. 終局對照）
│   ├── highlights_full_clear.png      # 4 桌 12–16 件全清終局展示圖
│   ├── multi40_initial_frames.png     # 多物件 40 桌初始桌面拼圖（T01–T40）
│   ├── multi40_final_frames.png       # 多物件 40 桌終局拼圖（T01–T40）
│   └── single16_final_frames.png      # 單件 16 桌終局拼圖（T01–T16）
└── scores/
    ├── summary.json                   # 彙整官方評分摘要
    ├── multi40/score-01..40.json      # 多物件 40 桌官方評分原檔
    └── single16/score-01..16.json     # 單件 16 桌官方評分原檔
```

---

## 6. 參考文獻（References）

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
