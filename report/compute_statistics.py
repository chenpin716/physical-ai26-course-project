"""重算 README 引用的所有統計量，並更新 report/repro/results.tsv。只讀取 repo 內的檔案，不需模擬器、模型或資料集。

- 成功率附 95% Wilson 分數區間。
- 相同初始條件的成對比較採雙尾精確 McNemar 檢定；獨立兩組的比較採雙尾 Fisher 精確檢定。
用法：.venv/bin/python report/compute_statistics.py
"""
import json
from math import comb, sqrt
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parent / "repro"
read = lambda n: pd.read_csv(R / f"{n}.tsv", sep="\t")

def wilson(s, n, z=1.959964):
    """成功率的 95% Wilson 分數區間（%）。"""
    p, d = s / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0, c - h), 100 * min(1, c + h)
def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)
def fisher(a, n1, b, n2):
    k, N = a + b, n1 + n2; p = [comb(n1, i) * comb(n2, k - i) / comb(N, k) for i in range(max(0, k - n2), min(k, n1) + 1)]
    ref = comb(n1, a) * comb(n2, b) / comb(N, k); return min(1.0, sum(x for x in p if x <= ref * (1 + 1e-9)))
def paired(x, y):
    up, down = int(((x == 0) & (y == 1)).sum()), int(((x == 1) & (y == 0)).sum())
    return f"{x.sum()}/{len(x)} → {y.sum()}/{len(y)}　失敗→成功 {up}　成功→失敗 {down}　p = {mcnemar(up, down):.2g}"
def title(t): print(f"\n== {t}")

def main():
    E = read("episode_outcomes"); D = read("initial_conditions"); S = read("state_machine_trials")
    def sel(model, test="public", seeds=range(42, 48)): return E[(E.model == model) & (E.test == test) & E.seed.isin(list(seeds))].reset_index(drop=True)

    title("1. 成功率")
    rows = []
    for m, t, s in [*((f"DP-V{i}", "public", [42]) for i in (1, 2, 3)), ("ACT-V3", "public", [42, 43]), ("ACT-V4", "public", [42, 43]), ("ACT-V5", "public", range(42, 48)), ("ACT-V5", "public", range(44, 48)),
                    ("ACT-V6", "public", range(42, 48)), *((f"ACT-V{i}", "extended", [42]) for i in (4, 5, 6)), ("ACT-V5", "close", [42]), ("ACT-V6", "close", [42])]:
        d = sel(m, t, s); print(f"{m:7s}{t:9s} 種子 {list(s)}  {d.success.sum()}/{len(d)} = {100 * d.success.mean():.1f}%  95% CI {'{:.1f}–{:.1f}%'.format(*wilson(d.success.sum(), len(d)))}  各種子 {d.groupby('seed').success.sum().tolist()}")
        rows.append(dict(model=m, evaluation=t, seeds=",".join(map(str, s)), successes=d.success.sum(), episodes=len(d), rate_percent=round(100 * d.success.mean(), 1), ci95_low=round(wilson(d.success.sum(), len(d))[0], 1), ci95_high=round(wilson(d.success.sum(), len(d))[1], 1)))
    pd.DataFrame(rows).to_csv(R / "results.tsv", sep="\t", index=False)

    title("2. 成對比較（相同初始條件，精確 McNemar 檢定）")
    for a, b, t, s in (("DP-V3", "ACT-V3", "public", [42]), ("ACT-V3", "ACT-V4", "public", [42, 43]), ("ACT-V4", "ACT-V5", "public", [42, 43]), ("ACT-V4", "ACT-V5", "extended", [42]),
                       ("ACT-V5", "ACT-V6", "public", range(42, 48)), ("ACT-V5", "ACT-V6", "extended", [42]), ("ACT-V5", "ACT-V6", "close", [42])):
        x, y = sel(a, t, s), sel(b, t, s); start = ["knife_x", "knife_y", "fork_x", "fork_y"]; assert np.allclose(x[start], y[start])
        print(f"{a} → {b}  {t:9s}{paired(x.success, y.success)}")

    title("3. 失敗回合分類（抬起：高度較初始上升 5 cm 以上）")
    for m, t in (("DP-V2", "public"), ("DP-V3", "public"), ("ACT-V3", "public"), ("ACT-V4", "public"), ("ACT-V4", "extended"), ("ACT-V5", "public"), ("ACT-V5", "extended"), ("ACT-V5", "close"), ("ACT-V6", "public"), ("ACT-V6", "extended"), ("ACT-V6", "close")):
        d = sel(m, t); f = d[d.success == 0]; k, q = f.knife_lift >= 5, f.fork_lift >= 5
        print(f"{m:7s}{t:9s} 失敗 {len(f)}/{len(d)}：餐刀未抬起 {(~k & q).sum()}　叉子未抬起 {(k & ~q).sum()}　兩件皆未抬起 {(~k & ~q).sum()}　兩件皆抬起 {(k & q).sum()}　| 全部回合 餐刀抬起 {(d.knife_lift >= 5).sum()} 叉子抬起 {(d.fork_lift >= 5).sum()}　盤子位移 > 3 cm {(d.plate_shift > 3).sum()}（最大 {d.plate_shift.max():.1f} cm）")

    title("4. ACT-V3：餐刀疊放於叉子上（第 13 秒餐刀較初始高 6 mm 以上）")
    d = sel("ACT-V3"); on = d.knife_height_13s > .6; a, b = d[on], d[~on]; fa, fb = (a.success == 0).sum(), (b.success == 0).sum()
    print(f"疊放 {len(a)} 回合，失敗 {fa}（{100 * fa / len(a):.1f}%）；未疊放 {len(b)} 回合，失敗 {fb}（{100 * fb / len(b):.1f}%）；Fisher p = {fisher(fa, len(a), fb, len(b)):.2g}")

    title("5. 叉子與餐刀的近距離配置（叉−刀 Δx 3.3–6.5 cm、Δy −9.5–−5 cm）")
    for m in ("ACT-V5", "ACT-V6"):
        d = sel(m); x, y = d.fork_x - d.knife_x, d.fork_y - d.knife_y; c = x.between(3.3, 6.5) & y.between(-9.5, -5)
        ok, f = d[d.success == 1], d[d.success == 0]
        print(f"{m} 區域內 {d[c].success.sum()}/{c.sum()}，區域外 {d[~c].success.sum()}/{(~c).sum()}　| 首次夾取時兩指中點高於叉子（cm）：成功回合中位數 {ok.first_grasp_height.median():.2f}（5–95 百分位 {ok.first_grasp_height.quantile(.05):.2f}–{ok.first_grasp_height.quantile(.95):.2f}，≥ 6.3 者 {(ok.first_grasp_height >= 6.3).sum()} 回合），失敗回合 {f.first_grasp_height.min():.2f}–{f.first_grasp_height.max():.2f}")

    box = lambda d: (d.fork_x - d.knife_x).between(3.3, 6.5) & (d.fork_y - d.knife_y).between(-9.5, -5)
    a, b = S[S.experiment == "grasp_rule_public_close"], S[S.experiment == "grasp_rule_public_random"]
    for n, q in (("近距離配置", a), ("隨機配置", b)):
        for c, l in (("original", "修改前"), ("adaptive", "修改後")):
            g = q[q.condition == c]; i = box(g); print(f"    狀態機（公開範圍，{n}，{l}）區域內 {g[i].success.sum()}/{i.sum()}（{100 * g[i].success.mean():.1f}%），區域外 {g[~i].success.sum()}/{(~i).sum()}（{100 * g[~i].success.mean():.1f}%）")
    V6 = D[D.dataset == "V6"]; used = {v: json.loads((R / f"v{v}_train_episodes.json").read_text()) for v in (5, 6)}
    for n, q in (("V4", V6[V6.episode < 200]), ("V5 訓練", V6[V6.episode.isin(used[5])]), ("V6 訓練", V6[V6.episode.isin(used[6])]), ("公開評估", sel("ACT-V6"))): print(f"    {n}：區域內 {box(q).sum()}/{len(q)}（{100 * box(q).mean():.1f}%）")

    title("6. ACT-V6 公開評估的失敗回合：盤子位移與夾爪橫向偏差")
    on = lambda d: d.fork_rest_height > -.2  # 平放桌面時為 -0.37 cm；高於此值表示叉子靠在盤緣上
    a = E[E.fork_rest_height.notna()]; p, q = a[on(a)], a[~on(a)]; x, y = (p.plate_shift > 3).sum(), (q.plate_shift > 3).sum()
    print(f"全部有軌跡的回合：盤子位移 > 3 cm 者，叉子初始靠在盤緣 {x}/{len(p)}，平放 {y}/{len(q)}；Fisher p = {fisher(x, len(p), y, len(q)):.2g}")
    for m in ("ACT-V5", "ACT-V6"):
        d = sel(m); p, q = d[on(d)], d[~on(d)]; x, y = (p.plate_shift > 3).sum(), (q.plate_shift > 3).sum(); ok = d[d.success == 1]; w = d.first_grasp_dx.abs() > 1.5; e = d.fork_x < 1
        print(f"{m}：盤子位移 > 3 cm 者，靠在盤緣 {x}/{len(p)}，平放 {y}/{len(q)}（Fisher p = {fisher(x, len(p), y, len(q)):.2g}）")
        print(f"    首次閉合時夾爪相對叉子的橫向偏差（cm）：成功回合中位數 {ok.first_grasp_dx.median():.2f}（5–95 百分位 {ok.first_grasp_dx.quantile(.05):.2f}–{ok.first_grasp_dx.quantile(.95):.2f}）；超過 1.5 cm 者 {w.sum()}/{len(d)}，其中叉子初始 x < 1 cm 者 {(w & e).sum()}/{e.sum()}，其餘 {(w & ~e).sum()}/{(~e).sum()}")
        z = d[(d.success == 0)][["seed", "episode", "fork_x", "fork_y", "fork_rest_height", "first_grasp_dx", "fork_shift_before_grasp", "plate_shift", "plate_move_delay_s"]]; print("    失敗回合\n" + z.round(2).to_string(index=False))
        print(f"    其餘回合於閉合前的叉子位移最大 {d[~((d.success == 0) & (d.fork_shift_before_grasp > 1))].fork_shift_before_grasp.max():.2f} cm")
    u, v = (sel(m).first_grasp_dx.abs() > 1.5 for m in ("ACT-V5", "ACT-V6")); b, c = (~u & v).sum(), (u & ~v).sum(); print(f"橫向偏差 > 1.5 cm：ACT-V5 {u.sum()} 回合，ACT-V6 {v.sum()} 回合；僅 ACT-V6 {b}，僅 ACT-V5 {c}，McNemar p = {mcnemar(b, c):.2g}")
    d = sel("ACT-V6"); d = d[(d.success == 0) & (d.plate_shift > 3)]
    for _, r in d.iterrows(): f0, k0 = (r.fork_end_x + r.plate_dx, r.fork_end_y + r.plate_dy), (r.knife_end_x + r.plate_dx, r.knife_end_y + r.plate_dy); print(f"    種子 {r.seed} episode {r.episode}：以盤子原位置計算，叉子 ({f0[0]:.1f}, {f0[1]:.1f})、餐刀 ({k0[0]:.1f}, {k0[1]:.1f})，位於目標區域內：{abs(f0[0] + 12) <= 5 and abs(f0[1]) <= 5 and abs(k0[0] - 12) <= 5 and abs(k0[1]) <= 5}")
    d = sel("ACT-V6"); r = d[(d.seed == 47) & (d.episode == 18)].iloc[0]; print(f"    種子 47 episode 18：叉子自最終高度上方 {r.fork_release_height:.1f} cm 處釋放，落下時橫向位移 {r.fork_release_dx:.1f} cm（300 回合最大值 {d.fork_release_dx.abs().max():.1f}）；叉子釋放高度中位數 {d.fork_release_height.median():.1f} cm")
    d = D[(D.dataset == "V6") & D.episode.isin([207, 223, 346])]; print("    因盤子被推動而排除的示範，叉子初始位置：" + "、".join(f"({r.fork_x:.1f}, {r.fork_y:.1f})" for _, r in d.iterrows()) + f"；ACT-V6 公開評估中靠在盤緣的叉子範圍 x {sel('ACT-V6')[on(sel('ACT-V6'))].fork_x.min():.1f}–{sel('ACT-V6')[on(sel('ACT-V6'))].fork_x.max():.1f}、y {sel('ACT-V6')[on(sel('ACT-V6'))].fork_y.min():.1f}–{sel('ACT-V6')[on(sel('ACT-V6'))].fork_y.max():.1f}")

    title("7. 擴展範圍評估：餐刀與叉子初始位置皆在公開範圍內／外")
    for m in ("ACT-V4", "ACT-V5", "ACT-V6"):
        d = sel(m, "extended"); c = d.knife_x.between(-10, 0) & d.knife_y.between(20, 30) & d.fork_x.between(0, 10) & d.fork_y.between(10, 20)
        print(f"{m} 範圍內 {d[c].success.sum()}/{c.sum()}，範圍外 {d[~c].success.sum()}/{(~c).sum()}")

    title("8. 狀態機（相同初始條件，精確 McNemar 檢定）")
    T = lambda e, c: S[(S.experiment == e) & (S.condition == c)].reset_index(drop=True)
    a, b = T("lift_target", "live_position"), T("lift_target", "fixed_at_grasp"); print("抬升目標：即時位置 → 夾取時位置　", paired(a.success, b.success)); far = a.knife_y.rank(method="first") > 50
    for n, q in (("餐刀較近的 50 回合", ~far), ("餐刀較遠的 50 回合", far)): print(f"    {n}（y {a[q].knife_y.min():.1f}–{a[q].knife_y.max():.1f} cm）", paired(a[q].success, b[q].success))
    a, b = T("pick_order", "knife_first"), T("pick_order", "fork_first"); print("順序：先餐刀 → 先叉子　", paired(a.success, b.success)); near = (a.fork_x >= 8) & (a.fork_y < 14.5)
    print("    叉子初始位置 x ≥ 8 cm 且 y < 14.5 cm　", paired(a[near].success, b[near].success))
    print("餐刀放置點距盤子中心：", "、".join(f"{c} {T('knife_place_offset', c).success.sum()}/100" for c in ("10cm", "13cm", "14cm")))
    print("叉子夾取點位移（近距離配置）：", "、".join(f"{c} {T('grasp_offset_close', c).success.sum()}/200" for c in ("0cm", "3cm", "4cm", "5cm", "6cm", "7cm", "8cm")))
    for g in ("public_close", "extended_close", "public_random", "extended_random"): print(f"夾取規則 {g:16s}", paired(T(f"grasp_rule_{g}", "original").success, T(f"grasp_rule_{g}", "adaptive").success))

    title("9. 示範資料的涵蓋（每格至少 2 筆視為達標）")
    def cells(a, b, ra, rb, na, nb):
        q = a.between(*ra) & b.between(*rb); i, j = (np.minimum(((v[q] - r[0]) / (r[1] - r[0]) * n).astype(int), n - 1) for v, r, n in ((a, ra, na), (b, rb, nb)))
        h = np.zeros((na, nb), int); np.add.at(h, (i, j), 1); return f"{(h >= 2).sum()}/{h.size}（最少 {h.min()} 筆）"
    V6 = D[D.dataset == "V6"]
    for n, d in (("V1", D[D.dataset == "V1"]), ("V2", D[D.dataset == "V2"]), ("V3", D[D.dataset == "V3"]), ("V4", V6[V6.episode < 200]), ("V5", V6[V6.episode < 300]), ("V6", V6)):
        both = d.knife_x.between(-10.5, .5) & d.knife_y.between(19.5, 30.5) & d.fork_x.between(-.5, 10.5) & d.fork_y.between(9.5, 20.5); g = np.hypot(d.fork_x - d.knife_x, d.fork_y - d.knife_y)
        print(f"{n} {len(d)} 筆　公開範圍：餐刀 {cells(d.knife_x, d.knife_y, (-10, 0), (20, 30), 3, 3)}　叉子 {cells(d.fork_x, d.fork_y, (0, 10), (10, 20), 3, 3)}　光照 {cells(d.light_intensity, d.light_temperature, (2500, 8000), (3000, 6500), 3, 3)}　顏色表述 {(d.reference == 'color').sum()} 筆"
              f"\n    擴展範圍：餐刀 {cells(d.knife_x, d.knife_y, (-25, 0), (10, 30), 5, 4)}　叉子 {cells(d.fork_x, d.fork_y, (0, 15), (10, 20), 3, 2)}　| 兩件皆在公開範圍內（容許 0.5 cm）{both.sum()} 筆　叉刀距離 {g.mean():.1f} ± {g.std():.1f} cm")

    for o, n in (("fork", "叉子"), ("knife", "餐刀")): print(f"V6 示範的{n}釋放：高於最終高度 {V6[o + '_release_height'].median():.1f} cm（中位數；5–95 百分位 {V6[o + '_release_height'].quantile(.05):.1f}–{V6[o + '_release_height'].quantile(.95):.1f}），落下時水平位移 {V6[o + '_release_shift'].median():.1f} cm（中位數；最大 {V6[o + '_release_shift'].max():.1f}）")

    title("10. 成功判定當下，夾爪指令仍為閉合的回合數")
    q = E[(E.success == 1) & E.gripper_closed_end.notna()]
    for (m, t), g in q.groupby(["model", "test"]): print(f"{m:7s}{t:9s}{int(g.gripper_closed_end.sum())}/{len(g)}")
    q = q[q.model.str.startswith("ACT") & (q.test == "public")]; print(f"ACT 公開評估合計 {int(q.gripper_closed_end.sum())}/{len(q)}")

if __name__ == "__main__":
    main()
