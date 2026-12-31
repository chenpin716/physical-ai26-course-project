"""繪製 README.md 與 README_zh.md 的圖（模型執行過程的截圖由 make_rollout_figure.py 產生）。

中文圖存為 <名稱>.png，英文圖存為 <名稱>_en.png；兩者使用相同的數據與程式，僅文字不同。

統計圖只讀取 report/repro/*.tsv。其餘圖需要本機資料：env_cameras、demo_example 讀取 datasets/local/cutlery-v6 的影片，
coverage 讀取課程驗證工具的輸出 stores/，pick_order 讀取餐具模型輪廓 outputs/act-v3/figs/mesh.npz。
用法：.venv/bin/python report/make_readme_figs.py（中文）；.venv/bin/python report/make_readme_figs.py en（英文）
"""
import glob, json, subprocess, sys
import av, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from compute_statistics import read, wilson

fp = subprocess.run(["fc-match", "-f", "%{file}", "Noto Sans CJK TC"], capture_output=True, text=True).stdout; fm.fontManager.addfont(fp)
plt.rcParams.update({"font.family": fm.FontProperties(fname=fp).get_name(), "axes.unicode_minus": False, "font.size": 13, "axes.edgecolor": "#c2c2c2", "text.color": "#191919"})
OUT = "report/figures/"; BLUE, RED, KNIFE, FORK, GREEN, GRAY, INK, MUT = "#257de0", "#d1262f", "#e07b2a", "#b04aa8", "#2a8f4f", "#9aa1ab", "#191919", "#555555"

EN = {
    "(a) Diffusion Policy：雜訊預測均方誤差": "(a) Diffusion Policy: noise-prediction MSE", "(b) ACT：L1 + 10 × KL": "(b) ACT: L1 + 10 × KL",
    "(a) 正面相機": "(a) Front camera", "(b) 腕部相機": "(b) Wrist camera", "正面相機": "Front camera", "腕部相機": "Wrist camera",
    "ResNet-18\nImageNet 預訓練": "ResNet-18\nImageNet weights", "Transformer\n編碼器\n4 層": "Transformer\nencoder\n4 layers", "Transformer\n解碼器\n1 層": "Transformer\ndecoder\n1 layer", "VAE 編碼器\n4 層": "VAE encoder\n4 layers",
    "正面、腕部影像\n各 480 × 640 × 3": "Front, wrist images\n480 × 640 × 3 each", "關節狀態（9 維）": "Joint state (9)", "示範動作序列\n100 步 × 8 維": "Demonstrated actions\n100 steps × 8", "潛在變數 z\n32 維": "Latent z\n32 values",
    "預測動作序列\n100 步 × 8 維\n（1.67 s）": "Predicted actions\n100 steps × 8\n(1.67 s)", "特徵維度 512，注意力頭數 8": "Width 512, 8 attention heads", "虛線：僅於訓練階段使用。\n推論階段無示範動作，z 設為 0。": "Dashed: used only in training.\nAt inference, z is set to 0.",
    "x（cm）": "x (cm)", "y（cm）": "y (cm)", "Δx = 叉子 x − 餐刀 x（cm）": "Δx = fork x − knife x (cm)", "Δy = 叉子 y − 餐刀 y（cm）": "Δy = fork y − knife y (cm)",
    "光照強度（×10³）": "Light intensity (×10³)", "光照條件": "Lighting", "光照條件\n色溫（×10³ K）": "Lighting\ncolor temp. (×10³ K)", "公開評估成功率（%）": "Public success rate (%)",
    "叉子": "Fork", "餐刀": "Knife", "盤子": "Plate", "成功": "Success", "失敗": "Failure", "訓練示範": "Training demonstration", "重疊區域": "Overlap",
    "叉子\n公開範圍": "Fork\npublic", "叉子\n擴展範圍": "Fork\nextended", "叉子\n目標區域": "Fork\ntarget", "叉子\n課程預設範圍": "Fork\ncourse default",
    "餐刀\n公開範圍": "Knife\npublic", "餐刀\n擴展範圍": "Knife\nextended", "餐刀\n目標區域": "Knife\ntarget", "餐刀\n課程預設範圍": "Knife\ncourse default", "機械手臂基座：(0, −50)": "Robot base: (0, −50)",
    "叉子初始位置": "Fork start", "叉子放置位置": "Fork placement", "叉子初始位置 x（cm）": "Fork start x (cm)", "叉子初始位置\ny（cm）": "Fork start\ny (cm)",
    "餐刀初始位置": "Knife start", "餐刀放置位置": "Knife placement", "餐刀初始位置 x（cm）": "Knife start x (cm)", "餐刀初始位置 y（cm）": "Knife start y (cm)", "餐刀初始位置\ny（cm）": "Knife start\ny (cm)",
    "初始狀態": "Start", "夾取叉子": "Grasp fork", "抬升叉子": "Lift fork", "放置叉子": "Place fork", "夾取餐刀": "Grasp knife", "抬升餐刀": "Lift knife", "結束": "End",
    "關節 {j}": "Joint {j}", "關節角度（rad）": "Joint angle (rad)", "夾爪開度\n（cm）": "Gripper\nopening (cm)", "時間（s）": "Time (s)", "訓練損失（對數刻度）": "Training loss (log scale)", "訓練步數（×10⁴）": "Training step (×10⁴)",
    "首次閉合時的橫向偏差（cm）": "Lateral offset at first closing (cm)", "種子 42：盤子位移 17.8 cm": "Seed 42: plate moved 17.8 cm", "種子 43、44：盤子位移 10.8、7.7 cm": "Seeds 43, 44: plate moved 10.8, 7.7 cm", "種子 47：盤子未移動": "Seed 47: plate not moved",
    "{n}（{k} 筆）": "{n} ({k})", "　": " ", "：": ": ", "：框內 {a} / {b}，框外 {e} / {g}": ": inside {a} / {b}, outside {e} / {g}", "：橫向偏差超過 1.5 cm 者 {a} / {b} 回合": ": offset above 1.5 cm in {a} / {b} trials"}
ENGLISH = "en" in sys.argv[1:]
def T(s, **v): return (EN[s] if ENGLISH else s).format(**v) if v else (EN[s] if ENGLISH else s)

def deco(a, grid="both"):
    a.grid(color="#e7e7e7", lw=.8, axis=grid); a.set_axisbelow(True); a.tick_params(colors=MUT, length=0); a.xaxis.label.set_color(MUT); a.yaxis.label.set_color(MUT)
    for s in ("top", "right", "left"): a.spines[s].set_visible(False)
def save(f, n):
    if ENGLISH: n = n.replace(".png", "_en.png")
    f.savefig(OUT + n, dpi=140, bbox_inches="tight", pad_inches=.12); plt.close(f); print(n)
def outcome(a, x, y, ok):
    a.scatter(x[ok], y[ok], s=46, c=BLUE, edgecolors="white", lw=.9, label=T("成功"), zorder=4); a.scatter(x[~ok], y[~ok], s=74, c=RED, marker="X", edgecolors="white", lw=.8, label=T("失敗"), zorder=5)

E, D, L = read("episode_outcomes"), read("initial_conditions"), read("training_loss")
def sel(m, t): return E[(E.model == m) & (E.test == t)]
V6 = D[D.dataset == "V6"]; SETS = {"V1": D[D.dataset == "V1"], "V2": D[D.dataset == "V2"], "V3": D[D.dataset == "V3"], "V4": V6[V6.episode < 200], "V5": V6[V6.episode < 300], "V6": V6}

def frames(ds, ep, steps):
    """回傳 {相機: [指定時間步的影像]}。"""
    root = f"datasets/local/{ds}/"; info = json.load(open(root + "meta/info.json")); out = {}
    m = pd.concat([pd.read_parquet(p) for p in glob.glob(root + "meta/episodes/**/*.parquet", recursive=True)]).set_index("episode_index").loc[ep]
    for cam in ("front", "wrist"):
        k = f"videos/observation.images.{cam}/"; t0 = m[k + "from_timestamp"]; got = []
        v = av.open(root + info["video_path"].format(video_key=f"observation.images.{cam}", chunk_index=int(m[k + "chunk_index"]), file_index=int(m[k + "file_index"])))
        s = v.streams.video[0]; v.seek(int(t0 / s.time_base), stream=s)
        for fr in v.decode(s):
            if fr.time >= t0 + steps[len(got)] / 60 - 1e-3:
                got.append(fr.to_ndarray(format="rgb24"))
                if len(got) == len(steps): break
        out[cam] = got
    return out
EP, STEPS, NAMES = 310, [0, 300, 420, 700, 1010, 1130, 1440], [T("初始狀態"), T("夾取叉子"), T("抬升叉子"), T("放置叉子"), T("夾取餐刀"), T("抬升餐刀"), T("結束")]
F = frames("cutlery-v6", EP, STEPS)

# 任務環境
f, ax = plt.subplots(1, 2, figsize=(12, 4.9)); lab = dict(fontsize=14, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=2.5, alpha=.9), arrowprops=dict(arrowstyle="-", color=INK, lw=1.2))
for a, c, t, q in zip(ax, ("front", "wrist"), (T("(a) 正面相機"), T("(b) 腕部相機")), (((T("叉子"), (287, 306), (190, 345)), (T("盤子"), (322, 294), (322, 225)), (T("餐刀"), (326, 322), (430, 345))), ((T("叉子"), (390, 60), (500, 95)), (T("盤子"), (325, 110), (190, 130)), (T("餐刀"), (334, 5), (215, 30))))):
    a.imshow(F[c][0]); a.set_axis_off(); a.set_title(t, fontsize=14, y=-.12)
    for n, xy, tx in q: a.annotate(n, xy, tx, **lab)
f.tight_layout(); save(f, "env_cameras.png")

# 座標系、初始位置範圍與目標區域
f, a = plt.subplots(figsize=(10.5, 8))
for x, y, w, h, c, ls, al in ((-25, 10, 25, 20, KNIFE, "--", .07), (0, 10, 15, 10, FORK, "--", .07), (-10, 20, 10, 10, KNIFE, "-", .3), (0, 10, 10, 10, FORK, "-", .3), (-25, 10, 10, 10, KNIFE, ":", 0), (12, 12, 3, 3, FORK, ":", 0)):
    a.add_patch(Rectangle((x, y), w, h, fc=c, alpha=al, ec="none")); a.add_patch(Rectangle((x, y), w, h, fc="none", ec=c, lw=2, ls=ls))
for x, t in ((-17, T("叉子\n目標區域")), (7, T("餐刀\n目標區域"))): a.add_patch(Rectangle((x, -5), 10, 10, fc="#dff0e3", ec=GREEN, lw=2)); a.text(x + 5, 0, t, ha="center", va="center", linespacing=1.5)
a.add_patch(Circle((0, 0), 3.65, fc="#cdeccf", ec=GREEN, lw=1.5)); a.text(0, 0, T("盤子"), ha="center", va="center")
for x, y, t in ((-5, 25, T("餐刀\n公開範圍")), (5, 15, T("叉子\n公開範圍")), (-20, 15, T("餐刀\n課程預設範圍")), (-17.5, 26.5, T("餐刀\n擴展範圍"))): a.text(x, y, t, ha="center", va="center", linespacing=1.5)
for t, xy, tx in ((T("叉子\n擴展範圍"), (13.6, 18.2), (21, 21.5)), (T("叉子\n課程預設範圍"), (15, 13.5), (21.5, 11))): a.annotate(t, xy, tx, ha="center", va="center", linespacing=1.5, arrowprops=dict(arrowstyle="-", color=MUT, lw=1.1))
a.annotate("", (0, -11.8), (0, -7), arrowprops=dict(arrowstyle="-|>", color=MUT, lw=1.6)); a.text(1.2, -9.6, T("機械手臂基座：(0, −50)"), color=MUT, va="center")
a.set_xlim(-28, 28); a.set_ylim(-12.5, 32.5); a.set_aspect("equal"); a.set_xlabel(T("x（cm）")); a.set_ylabel(T("y（cm）")); deco(a); save(f, "layout.png")

# 六個資料集的初始條件分布
f, ax = plt.subplots(3, 6, figsize=(16.5, 9.4), sharex="row", sharey="row"); plt.rcParams["font.size"] = 14
ROW = (("knife_x", "knife_y", 1, KNIFE, (-10, 20, 10, 10), T("x（cm）"), T("餐刀初始位置\ny（cm）"), (-27, 2), (8, 32)), ("fork_x", "fork_y", 1, FORK, (0, 10, 10, 10), T("x（cm）"), T("叉子初始位置\ny（cm）"), (-2, 17), (8, 22)),
       ("light_intensity", "light_temperature", 1000, BLUE, (2.5, 3, 5.5, 3.5), T("光照強度（×10³）"), T("光照條件\n色溫（×10³ K）"), (2.1, 8.4), (2.7, 6.8)))
for j, (n, d) in enumerate(SETS.items()):
    for i, (x, y, s, c, b, xl, yl, xr, yr) in enumerate(ROW):
        a = ax[i, j]; a.add_patch(Rectangle(b[:2], *b[2:], fc="#f1f1f1", ec=INK, lw=1.4, zorder=1)); a.scatter(d[x] / s, d[y] / s, s=12, c=c, alpha=.75, lw=0, zorder=3)
        a.set_xlim(*xr); a.set_ylim(*yr); a.set_xlabel(xl, fontsize=12.5); deco(a)
        if j == 0: a.set_ylabel(yl, linespacing=1.6)
    ax[0, j].set_title(T("{n}（{k} 筆）", n=n, k=len(d)), fontsize=16, pad=8)
f.tight_layout(h_pad=1.4); save(f, "data_distribution.png"); plt.rcParams["font.size"] = 13

# 示範範例：影像、關節角度與夾爪開度
d = pd.concat([pd.read_parquet(p, columns=["episode_index", "frame_index", "observation.state"]) for p in glob.glob("datasets/local/cutlery-v6/data/**/*.parquet", recursive=True)])
d = d[d.episode_index == EP].sort_values("frame_index"); s, t = np.stack(d["observation.state"]), d.frame_index.to_numpy() / 60
f = plt.figure(figsize=(15.5, 8.8)); g = f.add_gridspec(2, 7, top=.92, bottom=.615, hspace=.06, wspace=.04); h = f.add_gridspec(2, 1, top=.54, bottom=.07, height_ratios=[2, 1], hspace=.08)
for r, cam in enumerate(("front", "wrist")):
    for i in range(7):
        a = f.add_subplot(g[r, i]); a.imshow(F[cam][i]); a.set_xticks([]); a.set_yticks([])
        if r == 0: a.set_title(f"{NAMES[i]}\nt = {STEPS[i] / 60:.1f} s", fontsize=13.5)
        if i == 0: a.set_ylabel((T("正面相機"), T("腕部相機"))[r])
a = f.add_subplot(h[0]); b = f.add_subplot(h[1], sharex=a)
for j, (c, st) in enumerate(zip(("#257de0", "#f47230", "#00a888", "#d28e05", "#e24d8b", "#008a17", "#6a4ce2"), ("-", "--", "-.", ":", "-", "--", "-."))): a.plot(t, s[:, j], color=c, ls=st, lw=2, label=T("關節 {j}", j=j + 1))
a.set_ylabel(T("關節角度（rad）")); a.legend(ncol=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.19), fontsize=12); a.tick_params(labelbottom=False)
b.plot(t, (s[:, 7] + s[:, 8]) * 100, color=BLUE, lw=2); b.set_ylabel(T("夾爪開度\n（cm）"), linespacing=1.6); b.set_xlabel(T("時間（s）")); b.set_ylim(-.5, 9); a.set_xlim(0, t[-1])
for q in (a, b):
    deco(q)
    for x in STEPS[1:-1]: q.axvline(x / 60, color="#8a8a8a", ls=(0, (6, 4)), lw=1.1)
save(f, "demo_example.png")

# ACT 架構
f, a = plt.subplots(figsize=(15, 6)); a.set_xlim(0, 150); a.set_ylim(0, 60); a.set_axis_off()
def box(x, y, w, h, t, c, ls="-"): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=c, ec="#5b6470", lw=1.3, ls=ls)); a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=13, linespacing=1.45)
def arrow(*p, ls="-"):
    for u, v in zip(p[:-2], p[1:-1]): a.plot([u[0], v[0]], [u[1], v[1]], color="#5b6470", lw=1.5, ls=ls, solid_capstyle="round")
    a.annotate("", p[-1], p[-2], arrowprops=dict(arrowstyle="-|>", color="#5b6470", lw=1.5, ls=ls, shrinkA=0, shrinkB=0))
IN, NET, TR, OUTC = "#eef1f5", "#dceafb", "#fdeedd", "#dff0e3"
box(1, 23, 27, 10, T("正面、腕部影像\n各 480 × 640 × 3"), IN); box(1, 8, 27, 9, T("關節狀態（9 維）"), IN); box(1, 45, 27, 10, T("示範動作序列\n100 步 × 8 維"), IN, "--")
box(36, 23, 22, 10, T("ResNet-18\nImageNet 預訓練"), NET); box(36, 45, 22, 10, T("VAE 編碼器\n4 層"), TR, "--"); box(66, 45, 20, 10, T("潛在變數 z\n32 維"), TR, "--")
box(66, 17, 20, 16, T("Transformer\n編碼器\n4 層"), NET); box(95, 17, 20, 16, T("Transformer\n解碼器\n1 層"), NET); box(124, 17, 25, 16, T("預測動作序列\n100 步 × 8 維\n（1.67 s）"), OUTC)
arrow((28, 28), (36, 28)); arrow((58, 28), (66, 28)); arrow((28, 12.5), (62, 12.5), (62, 21), (66, 21)); arrow((86, 25), (95, 25)); arrow((115, 25), (124, 25)); arrow((28, 50), (36, 50), ls="--"); arrow((58, 50), (66, 50), ls="--"); arrow((76, 45), (76, 33)); arrow((32, 12.5), (32, 41), (47, 41), (47, 45), ls="--")
a.text(92, 50, T("虛線：僅於訓練階段使用。\n推論階段無示範動作，z 設為 0。"), fontsize=13, color=MUT, va="center", linespacing=1.5); a.text(75.5, 5, T("特徵維度 512，注意力頭數 8"), fontsize=12.5, color=MUT, ha="left", va="center")
save(f, "act_architecture.png")

# 訓練損失（DP 取 10 點移動中位數）
C = dict(zip(SETS, (("#257de0", "-"), ("#f47230", "--"), ("#00a888", "-"), ("#d28e05", "--"), ("#e24d8b", "-."), ("#008a17", ":")))); f, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for a, ms, ti in ((ax[0], ("DP-V1", "DP-V2", "DP-V3"), T("(a) Diffusion Policy：雜訊預測均方誤差")), (ax[1], ("ACT-V3", "ACT-V4", "ACT-V5", "ACT-V6"), T("(b) ACT：L1 + 10 × KL"))):
    for m in ms:
        q = L[L.model == m]; y = q.loss.rolling(10, min_periods=1).median() if m[0] == "D" else q.loss; c, st = C[m[-2:]]; a.plot(q.step / 1e4, y, color=c, ls=st, lw=2, label=m)
    a.set_yscale("log"); a.set_title(ti, fontsize=14, pad=10); a.set_xlabel(T("訓練步數（×10⁴）")); a.set_ylabel(T("訓練損失（對數刻度）")); a.legend(frameon=False); deco(a); a.minorticks_off()
ax[0].set_yticks([.001, .01, .1, 1], ["0.001", "0.01", "0.1", "1"]); ax[1].set_yticks([.1, 1, 10], ["0.1", "1", "10"]); f.tight_layout(w_pad=3); save(f, "loss.png")

# 課程驗證工具的涵蓋結果
f, ax = plt.subplots(2, 3, figsize=(16, 8.6))
for r, (v, k) in enumerate((("demos", "V1"), ("v6", "V6"))):
    for j, (o, n) in enumerate((("object_pose__knife", T("餐刀初始位置")), ("object_pose__fork", T("叉子初始位置")), ("image_augmentation__rect_light", T("光照條件")))):
        a = ax[r, j]; a.imshow(plt.imread(f"stores/cutlery-{v}/figures/{o}.png")); a.set_axis_off(); a.set_title(f"({'abcdef'[r * 3 + j]}) {k}" + T("　") + n, fontsize=16, y=-.1)
f.tight_layout(h_pad=1.5); save(f, "coverage.png")

# 公開評估成功率與 95% Wilson 區間
f, a = plt.subplots(figsize=(11.5, 5)); M = ["DP-V1", "DP-V2", "DP-V3", "ACT-V3", "ACT-V4", "ACT-V5", "ACT-V6"]; tick = []
for i, m in enumerate(M):
    d = sel(m, "public").success; n, k = len(d), int(d.sum()); p = 100 * k / n; lo, hi = wilson(k, n); act = m[0] == "A"
    a.bar(i, p, width=.42, color=BLUE if act else GRAY, label={2: "Diffusion Policy", 3: "ACT"}.get(i)); a.errorbar(i, p, [[p - lo], [hi - p]], color=INK, lw=1.5, capsize=5, capthick=1.5); a.text(i, hi + 2.5, f"{p:.1f}%", ha="center", va="bottom", fontsize=14); tick.append(f"{m}\n{k} / {n}")
a.set_xticks(range(7), tick, linespacing=1.5); a.set_ylim(0, 112); a.set_yticks(range(0, 101, 20)); a.set_ylabel(T("公開評估成功率（%）")); a.legend(frameon=False, loc="upper left"); deco(a, "y"); save(f, "progress.png")

# 叉子初始位置與餐刀放置位置的重疊（輪廓由 3D 模型沿 y 方向分段取最左與最右點）
mesh = np.load("outputs/act-v3/figs/mesh.npz")
def outline(P, root, sign):
    P = P[:, :2] * 100 * sign; e = np.linspace(P[:, 1].min(), P[:, 1].max(), 40); i = np.clip(np.digitize(P[:, 1], e) - 1, 0, 38); l, r = [], []
    for j in range(39):
        q = P[i == j, 0]
        if len(q): y = (e[j] + e[j + 1]) / 2; l.append((q.min(), y)); r.append((q.max(), y))
    return np.array(l + r[::-1]) + root
e = E[(E.model == "ACT-V3") & (E.test == "public") & (E.seed == 42) & (E.episode == 20)].iloc[0]; print("pick_order 範例：成功", e.success, "第 13 秒餐刀高度", e.knife_height_13s)
f, a = plt.subplots(figsize=(8.4, 8)); a.add_patch(Circle((0, 0), 3.65, fc="#cdeccf", ec=GREEN, lw=1.5)); a.text(0, 0, T("盤子"), ha="center", va="center")
a.add_patch(Polygon(outline(mesh["K"], (e.knife_x, e.knife_y), -1), fc=KNIFE)); a.add_patch(Polygon(outline(mesh["F"], (e.fork_x, e.fork_y), 1), fc=FORK))
a.add_patch(Polygon(outline(mesh["K"], (10, 0), -1), fc=KNIFE, alpha=.35, ec=KNIFE, lw=1.8, ls="--")); a.add_patch(Polygon(outline(mesh["F"], (-10, 0), 1), fc=FORK, alpha=.25, ec=FORK, lw=1.8, ls="--"))
for x, y, t, h in ((e.knife_x - 2.4, e.knife_y + 2, T("餐刀初始位置"), "right"), (e.fork_x + 2.6, e.fork_y + 3, T("叉子初始位置"), "left"), (12.3, -9, T("餐刀放置位置"), "left"), (-12.4, -9, T("叉子放置位置"), "right")): a.text(x, y, t, ha=h, va="center")
a.annotate(T("重疊區域"), (9.7, .8), (15.5, 4.5), ha="left", va="center", weight="bold", arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5)); a.set_xlim(-24, 24); a.set_ylim(-16.5, 31); a.set_aspect("equal"); a.set_xlabel(T("x（cm）")); a.set_ylabel(T("y（cm）")); deco(a); save(f, "pick_order.png")

# 擴展範圍評估：餐刀初始位置與結果（灰點為訓練示範）
USE = {"V4": range(200), "V5": json.load(open("report/repro/v5_train_episodes.json")), "V6": json.load(open("report/repro/v6_train_episodes.json"))}
f, ax = plt.subplots(1, 3, figsize=(15, 5.6), sharey=True)
for a, v, c in zip(ax, ("V4", "V5", "V6"), "abc"):
    d = sel("ACT-" + v, "extended"); q = V6[V6.episode.isin(USE[v])]; a.add_patch(Rectangle((-10, 20), 10, 10, fc="none", ec=INK, lw=1.5, zorder=3)); a.scatter(q.knife_x, q.knife_y, s=11, c="#b4bac3", lw=0, label=T("訓練示範"), zorder=2)
    outcome(a, d.knife_x, d.knife_y, d.success == 1); a.set_title(f"({c}) ACT-{v}" + T("：") + f"{d.success.sum()} / {len(d)}", fontsize=14.5, pad=10); a.set_xlabel(T("餐刀初始位置 x（cm）")); a.set_xlim(-26.5, 1.5); a.set_ylim(8.8, 31.5); deco(a)
ax[0].set_ylabel(T("餐刀初始位置 y（cm）")); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=3, frameon=False); f.tight_layout(rect=(0, .06, 1, 1)); save(f, "extended_range.png")

# 公開評估：叉子相對餐刀的初始位置與結果
f, ax = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
for a, v, c in zip(ax, ("V5", "V6"), "ab"):
    d = sel("ACT-" + v, "public"); x, y = d.fork_x - d.knife_x, d.fork_y - d.knife_y; m = x.between(3.3, 6.5) & y.between(-9.5, -5); outcome(a, x, y, d.success == 1); a.add_patch(Rectangle((3.3, -9.5), 3.2, 4.5, fc="none", ec=INK, lw=1.8, zorder=6))
    a.set_title(f"({c}) ACT-{v}" + T("：框內 {a} / {b}，框外 {e} / {g}", a=d[m].success.sum(), b=m.sum(), e=d[~m].success.sum(), g=(~m).sum()), fontsize=14.5, pad=10); a.set_xlabel(T("Δx = 叉子 x − 餐刀 x（cm）")); deco(a)
ax[0].set_ylabel(T("Δy = 叉子 y − 餐刀 y（cm）")); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=2, frameon=False); f.tight_layout(rect=(0, .06, 1, 1)); save(f, "close_configuration.png")

# 公開評估：首次閉合夾爪時，夾爪相對叉子的橫向偏差
f, ax = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
for a, v, c in zip(ax, ("V5", "V6"), "ab"):
    d = sel("ACT-" + v, "public"); w = d.first_grasp_dx.abs() > 1.5; a.axhspan(-1.5, 1.5, color="#f1f3f5", zorder=0); outcome(a, d.fork_x, d.first_grasp_dx, d.success == 1)
    a.set_title(f"({c}) ACT-{v}" + T("：橫向偏差超過 1.5 cm 者 {a} / {b} 回合", a=w.sum(), b=len(d)), fontsize=14.5, pad=10); a.set_xlabel(T("叉子初始位置 x（cm）")); a.set_ylim(-1.7, 3.6); deco(a)
line = dict(fontsize=12.5, va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=1.1))
ax[1].annotate(T("種子 43、44：盤子位移 10.8、7.7 cm"), (.4, 3), (2.1, 3.1), **line); ax[1].annotate(T("種子 42：盤子位移 17.8 cm"), (3.5, -.2), (4.4, -1.25), **line); ax[1].annotate(T("種子 47：盤子未移動"), (9.8, .6), (7.1, 1.85), **line)
ax[0].set_ylabel(T("首次閉合時的橫向偏差（cm）")); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=2, frameon=False); f.tight_layout(rect=(0, .06, 1, 1)); save(f, "lateral_offset.png")
