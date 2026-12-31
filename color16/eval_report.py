"""Clear success-rate aggregation and failure-mode diagnosis for Color16 Pi0.5 evaluations.

Can be imported by `scripts/evaluate_color16.py` or invoked standalone on any `summary.json`:
    .venv-sim/bin/python -m color16.eval_report outputs/eval/<run>/summary.json
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from color16.layout import L


REASON_ZH: dict[str, str] = {
    "ok": "完全正確 (進對籃、直立、靜止、位置/疊放合格)",
    "tipped_in_basket": "已放進正確籃子但倒掉 (Pick/搬運成功，Place 釋放高度或碰撞問題)",
    "not_picked_on_table": "仍留在桌上未收完 (Pick 沒夾到、逾時或控制器提早結束)",
    "dropped_off_table": "掉落桌外/地上 (夾持鬆脫或搬運碰撞)",
    "wrong_basket": "放錯籃子 (分類/目標遮罩或指令錯誤)",
    "bowl_stack_misaligned": "碗已進綠籃且直立，但疊碗 XY/Z 對齊偏差過大",
    "bowl_colors_mixed_stack": "黑碗與灰碗在綠籃內疊在一起 (未分色疊放)",
    "cup_overlap": "杯子已進紅籃且直立，但與鄰杯中心距 < 5.5 cm (異常重疊/套疊)",
    "cup_not_on_floor": "杯子在紅籃內但未平放籃底 (卡在籃緣或疊杯)",
    "unstable_moving": "在籃內但尚未靜止 (速度超過門檻)",
    "basket_other": "在籃內但未通過其他條件",
}

REASON_SHORT: dict[str, str] = {
    "ok": "ok",
    "tipped_in_basket": "tip",
    "not_picked_on_table": "unpicked",
    "dropped_off_table": "dropped",
    "wrong_basket": "wrong",
    "bowl_stack_misaligned": "stack",
    "bowl_colors_mixed_stack": "mix-stack",
    "cup_overlap": "overlap",
    "cup_not_on_floor": "rim/stack",
    "unstable_moving": "moving",
    "basket_other": "other",
}

DIAGNOSIS_ZH: dict[str, str] = {
    "PASS": "全部成功",
    "PLACE_TIPPED": "全進對籃但有物件倒掉 (Place 釋放需優化)",
    "STACK_OR_SLOT_ERROR": "全進對籃且直立，但疊碗偏位或杯距過近",
    "WRONG_BASKET": "放入錯誤籃子",
    "PREMATURE_DONE_SKIPPED": "控制器誤判完成提早結束 (純 RGB 偵測/濾除問題)",
    "TIMEOUT_INCOMPLETE": "步數用盡仍未收完 (動作過慢或反覆重試)",
    "DROPPED_OFF_TABLE": "物件掉落桌外",
    "PICK_FAILED": "夾取失敗未能入籃",
}


def classify_object_failure(
    info: dict,
    *,
    bowls_separated: bool = True,
    cups_separated: bool = True,
) -> str:
    """Return a single mutually exclusive diagnostic reason for one evaluated object."""
    if info.get("ok"):
        return "ok"
    if info.get("in_wrong_basket"):
        return "wrong_basket"
    if info.get("in_target_basket"):
        if float(info.get("upright", 1.0)) <= 0.90:
            return "tipped_in_basket"
        if info.get("kind") == "cup":
            if not info.get("on_floor", True):
                return "cup_not_on_floor"
            if float(info.get("speed_m_s", 0.0)) >= 0.08:
                return "unstable_moving"
            if info.get("cup_overlapped") or not cups_separated:
                return "cup_overlap"
            return "basket_other"
        if float(info.get("speed_m_s", 0.0)) >= 0.25:
            return "unstable_moving"
        if not bowls_separated:
            return "bowl_colors_mixed_stack"
        if info.get("base_ok"):
            return "bowl_stack_misaligned"
        return "basket_other"
    xyz = info.get("xyz") or (0.0, 0.0, L.TABLE_Z)
    if float(xyz[2]) < L.TABLE_Z - 0.04:
        return "dropped_off_table"
    return "not_picked_on_table"


def enrich_episode_diagnostics(ep: dict) -> dict:
    """Ensure every object has `failure_reason` and episode has `diagnosis` & delivery counts."""
    score = ep["score"]
    bowls_sep = bool(score.get("bowl_stack_separated", True))
    min_gap = score.get("min_cup_gap_m")
    cups_sep = (min_gap is None) or (float(min_gap) >= 0.055)

    per_obj = score.get("per_object", {})
    reason_counts: Counter[str] = Counter()
    delivered = 0
    for uid, info in per_obj.items():
        if info.get("in_target_basket"):
            delivered += 1
        reason = info.get("failure_reason")
        if not reason:
            reason = classify_object_failure(info, bowls_separated=bowls_sep, cups_separated=cups_sep)
            info["failure_reason"] = reason
        if reason != "ok":
            reason_counts[reason] += 1

    total = int(score.get("total_objects", len(per_obj)))
    score["basket_delivered"] = delivered
    score["basket_delivery_rate"] = (delivered / total) if total else 1.0
    score["failure_reason_counts"] = dict(reason_counts)

    if score.get("full_success"):
        diag = "PASS"
    elif reason_counts.get("wrong_basket", 0) > 0:
        diag = "WRONG_BASKET"
    elif delivered == total:
        if reason_counts.get("tipped_in_basket", 0) > 0:
            diag = "PLACE_TIPPED"
        else:
            diag = "STACK_OR_SLOT_ERROR"
    elif reason_counts.get("dropped_off_table", 0) > 0:
        diag = "DROPPED_OFF_TABLE"
    elif ep.get("controller_done") and reason_counts.get("not_picked_on_table", 0) > 0:
        diag = "PREMATURE_DONE_SKIPPED"
    elif int(ep.get("steps", 0)) >= int(ep.get("max_steps", 1)) and reason_counts.get("not_picked_on_table", 0) > 0:
        diag = "TIMEOUT_INCOMPLETE"
    else:
        diag = "PICK_FAILED"

    ep["diagnosis"] = diag
    return ep


def _parse_group_and_count(ep: dict) -> tuple[str, int] | None:
    """Map counts=(B,G,O,W) into (group, count_per_color) for 1..4 matrix display."""
    counts = tuple(int(c) for c in ep.get("counts", (0, 0, 0, 0)))
    if len(counts) != 4:
        return None
    names = ("black", "gray", "orange", "white")
    nonzero = [(names[i], counts[i]) for i in range(4) if counts[i] > 0]
    if len(nonzero) == 1 and 1 <= nonzero[0][1] <= 4:
        return nonzero[0]
    if len(nonzero) == 4 and len({c for _, c in nonzero}) == 1 and 1 <= counts[0] <= 4:
        return ("mixed_all4", counts[0])
    return None


def compute_diagnostics(summary: dict) -> dict:
    """Aggregate per-color, per-count, and failure-reason statistics across all episodes."""
    results = summary.get("results", [])
    for ep in results:
        enrich_episode_diagnostics(ep)

    total_objs = 0
    total_ok = 0
    total_delivered = 0
    obj_reasons: Counter[str] = Counter()
    ep_diags: Counter[str] = Counter()
    by_color: dict[str, dict[str, int | Counter]] = {
        c: {"total": 0, "delivered": 0, "ok": 0, "reasons": Counter()}
        for c in ("black", "gray", "orange", "white")
    }
    matrix: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))

    for ep in results:
        ep_diags[ep["diagnosis"]] += 1
        sc = ep["score"]
        total_objs += int(sc["total_objects"])
        total_ok += int(sc["completed_objects"])
        total_delivered += int(sc["basket_delivered"])
        for uid, info in sc.get("per_object", {}).items():
            color = info.get("color", uid.split("_")[0])
            reason = info["failure_reason"]
            if reason != "ok":
                obj_reasons[reason] += 1
            if color in by_color:
                by_color[color]["total"] += 1
                if info.get("in_target_basket"):
                    by_color[color]["delivered"] += 1
                if info.get("ok"):
                    by_color[color]["ok"] += 1
                elif reason != "ok":
                    by_color[color]["reasons"][reason] += 1
        gc = _parse_group_and_count(ep)
        if gc is not None:
            matrix[gc[0]][gc[1]].append(ep)

    by_color_clean = {}
    for c, d in by_color.items():
        tot = int(d["total"])
        ok = int(d["ok"])
        deliv = int(d["delivered"])
        top_reason = d["reasons"].most_common(1)[0][0] if d["reasons"] else "-"
        by_color_clean[c] = dict(
            total=tot,
            delivered=deliv,
            delivery_rate=(deliv / tot) if tot else None,
            ok=ok,
            completion_rate=(ok / tot) if tot else None,
            top_failure=top_reason,
            failures=dict(d["reasons"]),
        )

    summary["basket_delivery_rate"] = (total_delivered / total_objs) if total_objs else 0.0
    summary["diagnostics"] = dict(
        total_objects=total_objs,
        completed_objects=total_ok,
        basket_delivered=total_delivered,
        failed_objects=total_objs - total_ok,
        object_failure_reasons=dict(obj_reasons.most_common()),
        episode_diagnoses=dict(ep_diags.most_common()),
        by_color=by_color_clean,
    )
    return summary


def _pct(num: int, den: int) -> str:
    return f"{100.0 * num / den:.1f}%" if den > 0 else "N/A"


def render_markdown_report(summary: dict) -> str:
    """Render a concise Traditional-Chinese + metrics Markdown diagnostic report."""
    compute_diagnostics(summary)
    diag = summary["diagnostics"]
    results = summary.get("results", [])
    n_eps = len(results)
    full_ok = sum(1 for r in results if r["score"]["full_success"])
    tot_objs = diag["total_objects"]
    ok_objs = diag["completed_objects"]
    deliv_objs = diag["basket_delivered"]
    failed_objs = diag["failed_objects"]

    tot_bowls = sum(r["score"]["bowls_total"] for r in results)
    ok_bowls = sum(r["score"]["bowls_ok"] for r in results)
    tot_cups = sum(r["score"]["cups_total"] for r in results)
    ok_cups = sum(r["score"]["cups_ok"] for r in results)

    ph = summary.get("pick_horizon", summary.get("n_action_steps"))
    plh = summary.get("place_horizon", summary.get("n_action_steps"))
    h_str = f"pick={ph}/place={plh}" if ph != plh else f"n_action_steps={ph}"
    lines: list[str] = [
        f"# Color16 V1 閉環評估診斷報告 (`{summary.get('suite', 'custom')}`)",
        "",
        f"- **Metric Source**: `{summary.get('metric_source', 'pi05_closed_loop_policy')}` (Pure-RGB, Zero GT)",
        f"- **Checkpoint**: `{summary.get('checkpoint', '-')}`",
        f"- **設定**: `mode={summary.get('mode')}` | `mask={'ON' if summary.get('mask_enabled') else 'OFF'}` | `{h_str}` | `basket={summary.get('basket_profile')}`",
        f"- **耗時**: `{summary.get('wall_time_s', 0)}s` (`avg {summary.get('avg_steps', 0)} steps/ep`, `avg {summary.get('avg_recoveries', 0)} rec/ep`)",
        "",
        "## 1. 總體成功率 (一覽表)",
        "",
        "| 指標 | 數值 | 百分比 | 說明 |",
        "|---|---:|---:|---|",
        f"| **整集全收成功率 (Episode Full Success)** | `{full_ok} / {n_eps}` | **{_pct(full_ok, n_eps)}** | 該集所有物件皆通過嚴格物理評分且 0 放錯籃 |",
        f"| **物件完成率 (Object Completion)** | `{ok_objs} / {tot_objs}` | **{_pct(ok_objs, tot_objs)}** | 進對籃 + 直立 + 靜止 + 疊碗/杯距達標 |",
        f"| **物件進對籃率 (Basket Delivery)** | `{deliv_objs} / {tot_objs}` | **{_pct(deliv_objs, tot_objs)}** | 只要進對籃即計入 (與完成率的差 = Place 倒掉/偏位) |",
        f"| **碗完成率 (Bowls)** | `{ok_bowls} / {tot_bowls}` | {_pct(ok_bowls, tot_bowls)} | 綠籃分色疊碗 (`black` + `gray`) |",
        f"| **杯完成率 (Cups)** | `{ok_cups} / {tot_cups}` | {_pct(ok_cups, tot_cups)} | 紅籃獨立不倒不重疊 (`orange` + `white`) |",
        f"| **放錯籃次數 (Wrong Basket)** | `{summary.get('total_wrong_basket', 0)}` | - | 應為 `0` |",
        "",
        "## 2. 各顏色物件表現 (拆解 Pick/搬運 vs Place/站穩)",
        "",
        "| 顏色 | 類型 | 總數 | 進對籃 (Delivery) | 完全合格 (OK) | 主要失敗原因 |",
        "|---|---|---:|---:|---:|---|",
    ]

    kind_map = {"black": "碗", "gray": "碗", "orange": "杯", "white": "杯"}
    for color in ("black", "gray", "orange", "white"):
        c = diag["by_color"][color]
        if c["total"] == 0:
            continue
        top_r = c["top_failure"]
        top_txt = f"`{top_r}` ({c['failures'].get(top_r, 0)})" if top_r != "-" else "-"
        lines.append(
            f"| `{color}` | {kind_map[color]} | {c['total']} | "
            f"{c['delivered']}/{c['total']} ({_pct(c['delivered'], c['total'])}) | "
            f"**{c['ok']}/{c['total']} ({_pct(c['ok'], c['total'])})** | {top_txt} |"
        )

    # 1..4 per-object matrix (whenever any matching single-color or mixed_all4 cases exist)
    matrix: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for ep in results:
        gc = _parse_group_and_count(ep)
        if gc is not None:
            matrix[gc[0]][gc[1]].append(ep)

    if matrix:
        lines.extend([
            "",
            "## 3. 各物件 1~4 數量成功率矩陣 (Color × Count)",
            "",
            "| 測試群組 | 1 個 | 2 個 | 3 個 | 4 個 | 群組小計 |",
            "|---|---|---|---|---|---:|",
        ])
        group_labels = [
            ("black", "`black` (黑碗)"),
            ("gray", "`gray` (灰碗)"),
            ("orange", "`orange` (橘杯)"),
            ("white", "`white` (白杯)"),
            ("mixed_all4", "`mixed_all4` (四色各 N)"),
        ]
        for key, label in group_labels:
            if key not in matrix:
                continue
            cells = []
            g_ok = 0
            g_tot = 0
            g_full = 0
            g_eps = 0
            for n in (1, 2, 3, 4):
                eps = matrix[key].get(n, [])
                if not eps:
                    cells.append("-")
                    continue
                c_ok = sum(e["score"]["completed_objects"] for e in eps)
                c_tot = sum(e["score"]["total_objects"] for e in eps)
                c_full = sum(1 for e in eps if e["score"]["full_success"])
                g_ok += c_ok
                g_tot += c_tot
                g_full += c_full
                g_eps += len(eps)
                if c_full == len(eps):
                    cells.append(f"✅ {c_ok}/{c_tot}")
                else:
                    # Find dominant failure short tag in this cell
                    rc = Counter()
                    for e in eps:
                        rc.update(e["score"].get("failure_reason_counts", {}))
                    tag = REASON_SHORT.get(rc.most_common(1)[0][0], "fail") if rc else "fail"
                    cells.append(f"❌ {c_ok}/{c_tot} ({tag})")
            lines.append(
                f"| {label} | {' | '.join(cells)} | `{g_ok}/{g_tot}` ({_pct(g_ok, g_tot)}, full {g_full}/{g_eps}) |"
            )

    lines.extend([
        "",
        "## 4. 模型問題自動診斷 (Failure Taxonomy)",
        "",
        "### 4.1 物件層級失敗原因分佈",
        "",
        "| 失敗原因 | 件數 | 佔失敗物件比 | 診斷意義 |",
        "|---|---:|---:|---|",
    ])
    if failed_objs == 0:
        lines.append("| (無失敗物件) | 0 | 0.0% | 全部 100% 通過 |")
    else:
        for reason, cnt in diag["object_failure_reasons"].items():
            lines.append(
                f"| `{reason}` | **{cnt}** | {_pct(cnt, failed_objs)} | {REASON_ZH.get(reason, reason)} |"
            )

    lines.extend([
        "",
        "### 4.2 單集層級根因統計",
        "",
        "| 單集診斷類型 | 集數 | 說明 |",
        "|---|---:|---|",
    ])
    for dtag, cnt in diag["episode_diagnoses"].items():
        lines.append(f"| `{dtag}` | **{cnt} / {n_eps}** | {DIAGNOSIS_ZH.get(dtag, dtag)} |")

    lines.extend([
        "",
        "## 5. 逐集明細表",
        "",
        "| 測試案例 | (B,G,O,W) | 完成 | 進對籃 | 全過 | 診斷 | SW / REC | Steps | 影片 |",
        "|---|---|---:|---:|---|---|---:|---:|---|",
    ])
    for ep in results:
        sc = ep["score"]
        cnt_str = ",".join(str(x) for x in ep["counts"])
        full_icon = "✅" if sc["full_success"] else "❌"
        vid = ep.get("video")
        vid_cell = f"[{Path(vid).name}](file://{Path(vid).resolve()})" if vid else "-"
        lines.append(
            f"| `{ep['name']}` | `({cnt_str})` | {sc['completed_objects']}/{sc['total_objects']} | "
            f"{sc['basket_delivered']}/{sc['total_objects']} | {full_icon} | `{ep['diagnosis']}` | "
            f"{ep['switches']}/{ep['recoveries']} | {ep['steps']}/{ep['max_steps']} | {vid_cell} |"
        )
    lines.append("")
    return "\n".join(lines)


def print_console_summary(summary: dict) -> None:
    """Print a compact, scannable console summary table."""
    compute_diagnostics(summary)
    diag = summary["diagnostics"]
    results = summary.get("results", [])
    n_eps = len(results)
    full_ok = sum(1 for r in results if r["score"]["full_success"])
    tot = diag["total_objects"]
    ok = diag["completed_objects"]
    deliv = diag["basket_delivered"]

    print("\n================ Color16 V1 DIAGNOSTIC SUMMARY ================", flush=True)
    print(
        f"Episode Full Success : {full_ok}/{n_eps} ({_pct(full_ok, n_eps)})\n"
        f"Object Completion    : {ok}/{tot} ({_pct(ok, tot)})\n"
        f"Basket Delivery      : {deliv}/{tot} ({_pct(deliv, tot)})  [Delivery - OK = Place/Stack issues]\n"
        f"Wrong Basket         : {summary.get('total_wrong_basket', 0)}",
        flush=True,
    )
    print("\nPer-Color (OK / Delivered / Total):", flush=True)
    for color in ("black", "gray", "orange", "white"):
        c = diag["by_color"][color]
        if c["total"] == 0:
            continue
        print(
            f"  {color:6s}: OK {c['ok']:2d}/{c['total']:2d} ({_pct(c['ok'], c['total']):>5s}) | "
            f"Deliv {c['delivered']:2d}/{c['total']:2d} ({_pct(c['delivered'], c['total']):>5s}) | "
            f"top_fail={c['top_failure']}",
            flush=True,
        )
    if diag["object_failure_reasons"]:
        print("\nFailure Reasons (Object-level):", flush=True)
        for reason, cnt in diag["object_failure_reasons"].items():
            print(f"  {reason:26s}: {cnt:3d} ({_pct(cnt, diag['failed_objects'])})", flush=True)
    print("===============================================================\n", flush=True)


def write_summary_and_report(summary: dict, out_dir: Path) -> tuple[Path, Path]:
    """Enrich `summary`, write `summary.json` + `report.md`, and print console summary."""
    md = render_markdown_report(summary)
    summary_path = out_dir / "summary.json"
    report_path = out_dir / "report.md"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    report_path.write_text(md, encoding="utf-8")
    print_console_summary(summary)
    print(f"Report saved to: {report_path}", flush=True)
    return summary_path, report_path


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("Usage: python -m color16.eval_report <summary.json> [summary2.json ...]")
        sys.exit(2)
    for p_str in args:
        p = Path(p_str).resolve()
        data = json.loads(p.read_text(encoding="utf-8"))
        write_summary_and_report(data, p.parent)


if __name__ == "__main__":
    main()
