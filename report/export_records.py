"""由本機原始紀錄匯出 README 所引用的逐回合資料表（輸出至 report/repro/）。

需要本機的 datasets/local/、outputs/rollout/、outputs/act-v3/、outputs/act-v6/、outputs/cutlery-v3/ 與訓練紀錄；
匯出後的 TSV 已收錄於 repo，重算統計量與重繪圖表時不需再執行本程式。

位置單位皆為 cm，以盤子中心為原點；episode 與 trial 自 0 起算。
用法：.venv/bin/python report/export_records.py
"""
import glob, json, re
import numpy as np, pandas as pd

OUT = "report/repro/"
SETTLE = 60       # 重置後第 60 步（1 秒）餐具已靜止，作為初始高度的基準
AFTER_KNIFE = 780  # 第 780 步（13 秒），先餐刀後叉子的順序在此時已放下餐刀

def cm(p): return (np.asarray(p, float)[..., :2] - [7.0, 2.9]) * 100
def openings(cmd): return np.flatnonzero(np.diff((cmd < 0).astype(int)) == -1) + 1  # 夾爪指令由閉合轉為開啟的時間步
def save(rows, name):
    d = pd.DataFrame(rows).round(3); d.to_csv(OUT + name, sep="\t", index=False); print(name, d.shape)

# 1. 每筆示範的初始條件與釋放高度（V4、V5 為 V6 的前 200、300 筆）
rows = []
for ds, folder in (("V1", "cutlery-demos"), ("V2", "cutlery-v2"), ("V3", "cutlery-v3"), ("V6", "cutlery-v6")):
    cols = ["episode_index", "frame_index", "task_index", "action", "object_position.knife", "object_position.fork", "lighting.rect_light"]
    order = ("fork", "knife") if ds == "V6" else ("knife", "fork")  # 釋放順序
    d = pd.concat([pd.read_parquet(p, columns=cols) for p in glob.glob(f"datasets/local/{folder}/data/**/*.parquet", recursive=True)])
    tasks = pd.read_parquet(f"datasets/local/{folder}/meta/tasks.parquet"); color = {int(i) for t, i in tasks["task_index"].items() if "pink" in str(t)}
    for ep, g in d.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        r = g.iloc[0]; k, f, l = cm(r["object_position.knife"]), cm(r["object_position.fork"]), r["lighting.rect_light"]
        rows.append(dict(dataset=ds, episode=ep, knife_x=k[0], knife_y=k[1], fork_x=f[0], fork_y=f[1],
                         light_intensity=l[0], light_temperature=l[1], reference="color" if r.task_index in color else "name"))
        for o, c in zip(order, openings(np.stack(g.action)[:, 7])):
            q = 100 * np.stack(g[f"object_position.{o}"]); rows[-1] |= {f"{o}_release_height": q[c, 2] - q[-1, 2], f"{o}_release_shift": np.linalg.norm(q[-1, :2] - q[c, :2])}
save(rows, "initial_conditions.tsv")

# 2. 每個評估回合的結果（DP-V1 評估時尚未記錄軌跡，相關欄位留白）
def key(f):
    b = [json.loads(x) for x in open(f)]; ck = b[0].get("checkpoint", "")
    return b, (re.search(r"outputs/train/([^/]+)", ck) or [0, ck])[1]
FOLDER = {"DP-V1": "cutlery-df-50000", "DP-V2": "cutlery-v2-df-20000", "DP-V3": "cutlery-v3-df-100000",
          "ACT-V3": "cutlery-v3-act-80000", "ACT-V4": "cutlery-v4-act-80000", "ACT-V5": "cutlery-v5-act-80000", "ACT-V6": "cutlery-v6-act-80000"}
FORK_FIRST = ("ACT-V4", "ACT-V5", "ACT-V6")  # 先夾取叉子的模型；其餘模型首次閉合夾爪的對象為餐刀
LOGS = [(f, *key(f)) for f in sorted(glob.glob("outputs/rollout/202612*.jsonl"))]
rows = []
for f in sorted(glob.glob("report/eval_logs/*.jsonl")):
    model, test, seed = f.split("/")[-1][:-6].split("_"); b = [json.loads(x) for x in open(f)]
    src = [g for g, o, ck in LOGS if ck == FOLDER[model] and o[0].get("seed") == b[0]["seed"] and o[0].get("eval_sha256") == b[0]["eval_sha256"]
           and [(y["status"], y["factors"]) for y in o[1:]] == [(y["status"], y["factors"]) for y in b[1:]]]
    assert len(src) == 1, (f, src)
    for y in b[1:]:
        i, o = y["episode"], y["factors"]["object_position"]; k0, f0 = cm(o["knife"]), cm(o["fork"])
        r = dict(model=model, test=test, seed=int(seed[4:]), episode=i,
                 success=int(y["status"] == "succeeded"), knife_x=k0[0], knife_y=k0[1], fork_x=f0[0], fork_y=f0[1])
        if glob.glob(src[0][:-6] + ".*.npz"):
            z = np.load(f"{src[0][:-6]}.{i // 4 * 4:03d}.npz"); e = i % 4; n = int((~z["done"][:, e]).sum())
            k, t, p, h, a = (z[c][:n, e] * (1 if c == "actions" else 100) for c in ("knife", "fork", "plate", "fingers", "actions"))
            c = np.flatnonzero(a[:, 7] < 0); lift = lambda q: q[SETTLE:, 2].max() - q[SETTLE, 2]
            moved = np.flatnonzero(np.linalg.norm(p[:, :2] - p[SETTLE, :2], axis=1) > 1)  # 盤子水平位移超過 1 cm 的時間步
            g = c[0] if len(c) and model in FORK_FIRST else None                          # 首次閉合夾爪（夾取叉子）的時間步
            u = openings(a[:, 7]) if g is not None else []; u = u[0] if len(u) else None    # 首次開啟夾爪（釋放叉子）的時間步
            r |= dict(duration_s=n / 60, knife_lift=lift(k), fork_lift=lift(t), knife_height_13s=k[min(AFTER_KNIFE, n - 1), 2] - k[SETTLE, 2], fork_rest_height=t[SETTLE, 2] - p[SETTLE, 2],
                      first_grasp_height=np.nan if g is None else h[g, 2] - t[SETTLE, 2], first_grasp_dx=np.nan if g is None else h[g, 0] - t[SETTLE, 0],
                      fork_shift_before_grasp=np.nan if g is None else np.linalg.norm(t[g] - t[SETTLE]), plate_move_delay_s=np.nan if g is None or not len(moved) else (moved[0] - g) / 60,
                      fork_release_height=np.nan if u is None else t[u, 2] - t[-1, 2], fork_release_dx=np.nan if u is None else t[-1, 0] - t[u, 0],
                      plate_shift=np.linalg.norm(p[-1, :2] - p[SETTLE, :2]), plate_dx=p[-1, 0] - p[SETTLE, 0], plate_dy=p[-1, 1] - p[SETTLE, 1], gripper_closed_end=int(a[-1, 7] < 0),
                      knife_end_x=(k[-1] - p[-1])[0], knife_end_y=(k[-1] - p[-1])[1], fork_end_x=(t[-1] - p[-1])[0], fork_end_y=(t[-1] - p[-1])[1])
        rows.append(r)
save(rows, "episode_outcomes.tsv")

# 3. 狀態機修改前後，在相同初始條件下的單次執行結果
A, B, C = "outputs/cutlery-v3/", "outputs/act-v3/variants/", "outputs/act-v6/sim/"
RUNS = [("lift_target", "live_position", [A + "before-public"]), ("lift_target", "fixed_at_grasp", [A + "after-public"]),
        ("pick_order", "knife_first", [B + "base" + s for s in ("", "-11", "-12", "-13")]), ("pick_order", "fork_first", [B + "forkfirst" + s for s in ("", "-11", "-12", "-13")]),
        ("knife_place_offset", "10cm", [B + "base"]), ("knife_place_offset", "13cm", [B + "knife13"]), ("knife_place_offset", "14cm", [B + "knife14"]),
        *[("grasp_offset_close", f"{c}cm", [C + ("near-old" if c == 0 else f"near-fix{c}")]) for c in (0, 3, 4, 5, 6, 7, 8)],
        *[(f"grasp_rule_{g}", r, [f"{C}c-{s}-{q}-{i}" for i in (101, 102)]) for g, s in (("public_close", "near"), ("extended_close", "wnear"), ("public_random", "pub"), ("extended_random", "wide"))
          for r, q in (("original", "old"), ("adaptive", "new"))]]
rows = []
for exp, cond, files in RUNS:
    z = [np.load(f + ".npz") for f in files]; ok, k, f = (np.concatenate([q[c] if c == "ok" else q[c][30] for q in z]) for c in ("ok", "knife", "fork"))
    rows += [dict(experiment=exp, condition=cond, trial=i, knife_x=a[0], knife_y=a[1], fork_x=b[0], fork_y=b[1], success=int(s)) for i, (s, a, b) in enumerate(zip(ok, cm(k), cm(f)))]
save(rows, "state_machine_trials.tsv")

# 4. 訓練損失（每 100 步一筆）
rows = []
for m, p in (("DP-V1", "outputs/train/cutlery-df-50000.log"), ("DP-V2", "outputs/train/cutlery-v2-df-20000.log"), ("DP-V3", "outputs/train/cutlery-v3-df-100000.log"),
             *((f"ACT-V{i}", f"outputs/act-v{i}/train.log") for i in (3, 4, 5, 6))):
    rows += [dict(model=m, step=(i + 1) * 100, loss=float(v)) for i, v in enumerate(re.findall(r"step:[0-9.]+K? .*?loss:([0-9.]+)", open(p, errors="ignore").read()))]
save(rows, "training_loss.tsv")
