"""將 ACT-V6 執行公開評估時擷取的截圖排列成圖；僅裁切、縮放並加上標籤。用法：.venv/bin/python report/make_rollout_figure.py"""
import json, numpy as np
from PIL import Image, ImageDraw, ImageFont
import subprocess

RUNS = [("outputs/screenshots/env0/ep000", "outputs/rollout/20261228-182842", 0),
        ("outputs/screenshots/env1/ep001", "outputs/rollout/20261228-183015", 1)]
TEXT = {
    "en": ["(a) Start", "(b) Move to fork", "(c) Grasp fork", "(d) Lift fork", "(e) Place fork", "(f) Grasp knife", "(g) Lift knife", "(h) Success"],
    "zh": ["(a) 初始狀態", "(b) 移至叉子上方", "(c) 夾取叉子", "(d) 抬升叉子", "(e) 放置叉子", "(f) 夾取餐刀", "(g) 抬升餐刀", "(h) 判定成功"]}
W, H, GAP, TOP, COLS = 460, 400, 8, 42, 4

def steps(log, e):  # 由軌跡紀錄決定各階段的時間步
    assert [json.loads(x) for x in open(log + ".jsonl")][1 + e]["status"] == "succeeded"
    z = np.load(log + ".000.npz"); n = int((~z["done"][:, e]).sum())
    up = {o: np.flatnonzero(z[o][60:n, e, 2] > z[o][60, e, 2] + .03) + 60 for o in ("fork", "knife")}
    return [30, up["fork"][0] - 120, up["fork"][0] - 20, up["fork"][0] + 60, up["fork"][-1] + 70, up["knife"][0] - 20, up["knife"][0] + 60, n - 1], n

font = subprocess.run(["fc-match", "-f", "%{file}|%{index}", "Noto Sans CJK TC:medium"], capture_output=True, text=True).stdout.split("|")
font = ImageFont.truetype(font[0], 25, index=int(font[1]))
for lang, names in TEXT.items():
    for r, (folder, log, e) in enumerate(RUNS):
        S, n = steps(log, e); S = [int(s) // 10 * 10 for s in S]  # 截圖每 10 步一張，取最接近者
        if lang == "en": print(folder, "步數", S, "結束", n, "約 %.1f 秒" % (n / 60))
        sheet = Image.new("RGB", (COLS * (W + GAP) - GAP, 2 * (H + TOP + GAP) - GAP), "white"); d = ImageDraw.Draw(sheet)
        for i, (s, name) in enumerate(zip(S, names)):
            x, y = i % COLS * (W + GAP), i // COLS * (H + TOP + GAP)
            im = Image.open(f"{folder}/close_{s:04d}.jpg").crop((200, 60, 1120, 860)).resize((W, H), Image.LANCZOS)
            name += ("　" if lang == "zh" else "   ") + f"t = {s / 60:.1f} s"
            d.text((x + W // 2, y + TOP // 2), name, font=font, fill="#191919", anchor="mm"); sheet.paste(im, (x, y + TOP))
        sheet.save(f"report/figures/rollout{r + 1}_{lang}.png")
