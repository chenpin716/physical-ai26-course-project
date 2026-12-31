"""Unit tests for Color16 diagnostic reporting and per_object_1to4 suite sampling."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("COLOR16_BASKETS", "farther")
REPO_ROOT = Path(os.environ.get("PHYSICALAI_REPO_ROOT", str(Path(__file__).resolve().parents[4])))
for _p in (str(REPO_ROOT / "advanced_v1" / "env"), str(REPO_ROOT / "advanced_v1" / "lib"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from color16.eval_report import classify_object_failure, compute_diagnostics, render_markdown_report
from color16.layout import L, sample
from scripts.evaluate_color16 import SUITES, source_stacks_for_case


def test_all_eval_suites_sample_cleanly() -> None:
    assert "per_object_1to4" in SUITES
    assert len(SUITES["per_object_1to4"]) == 20
    for suite_name, cases in SUITES.items():
        for case in cases:
            stacks = source_stacks_for_case(case)
            layout = sample(*case.counts, seed=case.seed, stacks=stacks)
            assert len(layout.poses()) == sum(case.counts), f"{suite_name}/{case.name} count mismatch"


def test_failure_classifier_covers_all_causes() -> None:
    assert classify_object_failure({"ok": True}) == "ok"
    assert classify_object_failure({"ok": False, "in_wrong_basket": True}) == "wrong_basket"
    assert (
        classify_object_failure({"ok": False, "in_target_basket": True, "upright": 0.4, "kind": "cup"})
        == "tipped_in_basket"
    )
    assert (
        classify_object_failure(
            {"ok": False, "in_target_basket": True, "upright": 0.99, "kind": "cup", "on_floor": False}
        )
        == "cup_not_on_floor"
    )
    assert (
        classify_object_failure(
            {"ok": False, "in_target_basket": True, "upright": 0.99, "kind": "cup", "on_floor": True, "speed_m_s": 0.0},
            cups_separated=False,
        )
        == "cup_overlap"
    )
    assert (
        classify_object_failure(
            {"ok": False, "in_target_basket": True, "upright": 0.99, "kind": "bowl", "base_ok": True, "speed_m_s": 0.0}
        )
        == "bowl_stack_misaligned"
    )
    assert (
        classify_object_failure(
            {"ok": False, "in_target_basket": True, "upright": 0.99, "kind": "bowl", "base_ok": True, "speed_m_s": 0.0},
            bowls_separated=False,
        )
        == "bowl_colors_mixed_stack"
    )
    assert (
        classify_object_failure(
            {"ok": False, "in_target_basket": False, "xyz": [7.0, 2.9, L.TABLE_Z - 0.15]}
        )
        == "dropped_off_table"
    )
    assert (
        classify_object_failure(
            {"ok": False, "in_target_basket": False, "xyz": [7.0, 2.9, L.TABLE_Z + 0.002]}
        )
        == "not_picked_on_table"
    )


def test_render_markdown_matrix_and_diagnosis() -> None:
    summary = {
        "metric_source": "pi05_closed_loop_policy",
        "checkpoint": "/tmp/ckpt",
        "basket_profile": "farther",
        "suite": "per_object_1to4",
        "mode": "dp",
        "mask_enabled": True,
        "n_action_steps": 25,
        "total_wrong_basket": 0,
        "wall_time_s": 10.0,
        "avg_steps": 300.0,
        "avg_recoveries": 0.5,
        "results": [
            {
                "name": "p01_black_1",
                "counts": [1, 0, 0, 0],
                "steps": 280,
                "max_steps": 900,
                "controller_done": True,
                "switches": 2,
                "recoveries": 0,
                "score": {
                    "total_objects": 1,
                    "completed_objects": 1,
                    "full_success": True,
                    "bowls_total": 1,
                    "bowls_ok": 1,
                    "bowl_stack_separated": True,
                    "cups_total": 0,
                    "cups_ok": 0,
                    "min_cup_gap_m": None,
                    "wrong_basket": 0,
                    "per_object": {
                        "black_0": {
                            "kind": "bowl",
                            "color": "black",
                            "in_target_basket": True,
                            "in_wrong_basket": False,
                            "upright": 1.0,
                            "speed_m_s": 0.0,
                            "xyz": [6.7, 2.7, L.BASKET_FLOOR_Z],
                            "base_ok": True,
                            "ok": True,
                        }
                    },
                },
            },
            {
                "name": "p10_orange_2",
                "counts": [0, 0, 2, 0],
                "steps": 520,
                "max_steps": 900,
                "controller_done": True,
                "switches": 4,
                "recoveries": 0,
                "score": {
                    "total_objects": 2,
                    "completed_objects": 1,
                    "full_success": False,
                    "bowls_total": 0,
                    "bowls_ok": 0,
                    "bowl_stack_separated": True,
                    "cups_total": 2,
                    "cups_ok": 1,
                    "min_cup_gap_m": None,
                    "wrong_basket": 0,
                    "per_object": {
                        "orange_0": {
                            "kind": "cup",
                            "color": "orange",
                            "in_target_basket": True,
                            "in_wrong_basket": False,
                            "upright": 0.99,
                            "speed_m_s": 0.0,
                            "on_floor": True,
                            "xyz": [7.2, 2.7, L.BASKET_FLOOR_Z],
                            "ok": True,
                        },
                        "orange_1": {
                            "kind": "cup",
                            "color": "orange",
                            "in_target_basket": True,
                            "in_wrong_basket": False,
                            "upright": 0.20,
                            "speed_m_s": 0.0,
                            "on_floor": True,
                            "xyz": [7.3, 2.7, L.BASKET_FLOOR_Z],
                            "ok": False,
                        },
                    },
                },
            },
        ],
    }
    md = render_markdown_report(summary)
    assert "各物件 1~4 數量成功率矩陣" in md
    assert "✅ 1/1" in md
    assert "❌ 1/2 (tip)" in md
    assert "PLACE_TIPPED" in md
    assert summary["diagnostics"]["basket_delivered"] == 3
    assert summary["diagnostics"]["completed_objects"] == 2
