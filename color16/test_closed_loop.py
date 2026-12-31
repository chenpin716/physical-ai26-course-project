"""CPU unit tests for pure-RGB closed-loop Color16 DP + SADP + Target-Mask controller."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from color16.closed_loop import (
    DetectedTarget,
    OnlineRGBController,
    SwitchConfig,
    destination_mask,
    estimate_tabletop_targets,
    project_point,
    unproject_to_z,
)
from color16.controller import Cue, Episode, Item, cup_slot_columns
from color16.layout import L, SLOTS


def test_project_unproject_roundtrip():
    for x, y, z in [
        (7.00, 2.95, L.TABLE_Z + 0.05),
        (6.65, 2.92, L.TABLE_Z + 0.035),
        (7.35, 3.04, L.TABLE_Z + 0.137),
        (6.84, 2.685, L.BASKET_FLOOR_Z + 0.10),
    ]:
        u, v = project_point(x, y, z)
        rx, ry = unproject_to_z(u, v, z)
        assert rx == pytest.approx(x, abs=1e-6)
        assert ry == pytest.approx(y, abs=1e-6)


def test_destination_mask_matches_place_and_stack():
    place_cue = Cue("Place the cup.", "slot/orange/1", "orange_0", "slot/orange/1", 0)
    stack_cue = Cue("Stack the bowl.", "black_0", "black_1", "slot/black/0", 2)
    m_place = destination_mask(place_cue, approach=True)
    m_stack = destination_mask(stack_cue, approach=True)
    assert m_place.shape == (480, 640) and m_place.dtype == bool and m_place.sum() > 20
    assert m_stack.shape == (480, 640) and m_stack.dtype == bool and m_stack.sum() > 20
    # Stacked level 2 waypoint must sit higher in image (smaller y/row) than level 0 place.
    place_bowl = Cue("Place the bowl.", "slot/black/0", "black_0", "slot/black/0", 0)
    assert m_stack.nonzero()[0].mean() < destination_mask(place_bowl, approach=True).nonzero()[0].mean()


def _disk_mask(u, v, r=10):
    yy, xx = np.ogrid[:480, :640]
    return (xx - u) ** 2 + (yy - v) ** 2 <= r * r


def test_online_controller_dp_pick_place_stack_and_chunk_reset():
    # Scene: one tall stacked gray bowl + one orange cup on table.
    u_bowl, v_bowl = project_point(6.95, 2.93, L.TABLE_Z + 0.035 + 2 * L.BOWL_STACK_STEP)
    u_cup, v_cup = project_point(7.20, 2.95, L.TABLE_Z + 0.05)
    gx, gy = SLOTS["slot/gray/0"]
    u_dest, v_dest = project_point(gx, gy, L.BASKET_FLOOR_Z + 0.043)

    state = {"remaining": ["bowl", "cup"], "placed_bowl": False}

    class FakeDetector:
        def candidates(self, rgb):
            out = []
            if "bowl" in state["remaining"]:
                out.append(NS(color="gray", mask=_disk_mask(u_bowl, v_bowl, 12)))
            if "cup" in state["remaining"]:
                out.append(NS(color="orange", mask=_disk_mask(u_cup, v_cup, 10)))
            if state["placed_bowl"]:
                out.append(NS(color="gray", mask=_disk_mask(u_dest, v_dest, 12)))
            return out

    cfg = SwitchConfig(confirm_frames=2, min_pick_steps=2, min_place_steps=2)
    ctrl = OnlineRGBController(FakeDetector(), mode="dp", mask_enabled=True, switch_cfg=cfg)
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)

    # Step 0: DP must choose the tall stacked gray bowl BEFORE the cup!
    out0, txt0, sw0 = ctrl.step(0, rgb, (7.0, 2.75, 0.95), 0.06)
    assert txt0 == "Pick the bowl." and sw0 is True
    assert not np.array_equal(out0, rgb)  # cyan target mask applied

    # Steps 1..3: grip bowl rim (~6 mm) and lift to ph4 height (+0.31 m) -> Place the bowl.
    for s in (1, 2):
        _, txt, sw = ctrl.step(s, rgb, (6.95, 2.93, L.TABLE_Z + 0.31), 0.006)
    out_p, txt_p, sw_p = ctrl.step(3, rgb, (6.95, 2.93, L.TABLE_Z + 0.31), 0.006)
    assert txt_p == "Place the bowl." and sw_p is True
    assert not np.array_equal(out_p, rgb)  # destination dot applied
    state["remaining"].remove("bowl")

    # Steps 4..6: release over green basket with real destination RGB confirmation -> Pick the cup.!
    state["placed_bowl"] = True
    for s in (4, 5):
        _, txt, sw = ctrl.step(s, rgb, (gx, gy, L.TABLE_Z + 0.32), 0.056)
        assert txt == "Place the bowl." and sw is False
    out_c, txt_c, sw_c = ctrl.step(6, rgb, (gx, gy, L.TABLE_Z + 0.32), 0.056)
    assert txt_c == "Pick the cup." and sw_c is True
    assert len(ctrl.placed["gray"]) == 1

    # Confirm second gray bowl would produce "Stack the bowl."
    assert ctrl._next_slot_and_level("gray") == ("slot/gray/0", 1)
    assert not ctrl.done


def test_online_controller_drop_recovery_and_no_mask_ablation():
    u_cup, v_cup = project_point(7.15, 2.95, L.TABLE_Z + 0.05)

    class SingleCupDetector:
        def candidates(self, rgb):
            return [NS(color="orange", mask=_disk_mask(u_cup, v_cup, 10))]

    cfg = SwitchConfig(confirm_frames=2, min_pick_steps=2, min_place_steps=2)
    ctrl = OnlineRGBController(SingleCupDetector(), mode="dp", mask_enabled=False, switch_cfg=cfg)
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)

    out0, txt0, sw0 = ctrl.step(0, rgb, (7.0, 2.75, 0.95), 0.056)
    assert txt0 == "Pick the cup." and sw0 is True
    assert np.array_equal(out0, rgb)  # no-mask ablation preserves RGB untouched

    # Lift with object (~6 mm rim) -> Place the cup.
    for s in (1, 2, 3):
        _, txt, sw = ctrl.step(s, rgb, (7.15, 2.95, L.TABLE_Z + 0.31), 0.006)
    assert txt == "Place the cup." and sw is True

    # Drop outside red basket after >=20 place steps -> must enter recover_empty BEFORE selecting again!
    for s in range(4, 24):
        _, txt, sw = ctrl.step(s, rgb, (7.0, 2.95, L.TABLE_Z + 0.31), 0.006)
    _, txt_rec, sw_rec = ctrl.step(24, rgb, (7.0, 2.95, L.TABLE_Z + 0.31), 0.056)
    assert sw_rec is True and txt_rec == ""
    assert ctrl.action_mode == "recover_empty"
    assert ctrl.recoveries == 1
    assert ctrl.place_outcomes["dropped"] == 1
    assert len(ctrl.placed.get("orange", [])) == 0

    # After physical recovery finishes, next step re-acquires Pick the cup. once cleanly!
    ctrl.notify_recovery_complete()
    _, txt_after, sw_after = ctrl.step(25, rgb, (7.0, 2.75, 0.95), 0.056)
    assert txt_after == "Pick the cup." and sw_after is True
    assert ctrl.action_mode == "policy"


def test_score_final_state_checks_stacks_and_separation():
    from scripts.evaluate_color16 import score_final_state

    bx_b, by_b = SLOTS["slot/black/0"]
    bx_g, by_g = SLOTS["slot/gray/0"]
    cx_o, cy_o = SLOTS["slot/orange/0"]
    cx_w, cy_w = SLOTS["slot/white/0"]

    uids = ["black_0", "black_1", "gray_0", "orange_0", "white_0"]
    pos = {
        "black_0": (bx_b, by_b, L.BASKET_FLOOR_Z),
        "black_1": (bx_b + 0.005, by_b - 0.004, L.BASKET_FLOOR_Z + L.BOWL_STACK_STEP),
        "gray_0": (bx_g, by_g, L.BASKET_FLOOR_Z),
        "orange_0": (cx_o, cy_o, L.BASKET_FLOOR_Z),
        "white_0": (cx_w, cy_w, L.BASKET_FLOOR_Z),
    }
    up = {u: 0.99 for u in uids}
    spd = {u: 0.002 for u in uids}

    ok = score_final_state(uids, pos, up, spd)
    assert ok["full_success"] is True
    assert ok["object_completion_rate"] == pytest.approx(1.0)
    assert ok["wrong_basket"] == 0

    # Mixed-color stack (gray bowl placed on top of black stack) must fail bowl stack separation!
    bad_pos = dict(pos)
    bad_pos["gray_0"] = (bx_b, by_b, L.BASKET_FLOOR_Z + 2 * L.BOWL_STACK_STEP)
    bad = score_final_state(uids, bad_pos, up, spd)
    assert bad["full_success"] is False
    assert bad["bowl_stack_separated"] is False
    assert bad["bowls_ok"] == 0

    # Wrong basket (cup inside green basket) must be flagged.
    wrong_pos = dict(pos)
    wrong_pos["orange_0"] = (bx_g, by_g, L.BASKET_FLOOR_Z)
    wrong = score_final_state(uids, wrong_pos, up, spd)
    assert wrong["full_success"] is False
    assert wrong["wrong_basket"] == 1


def test_online_controller_filters_already_placed_basket_items():
    u_g, v_g = project_point(*SLOTS["slot/gray/0"], L.BASKET_FLOOR_Z + 0.043)
    u_stack, v_stack = project_point(6.782, 2.979, L.TABLE_Z + 0.043 + L.BOWL_STACK_STEP)
    u_t, v_t = project_point(7.10, 2.96, L.TABLE_Z + 0.075)
    cands = [
        NS(color="gray", mask=_disk_mask(u_g, v_g, 12)),
        NS(color="gray", mask=_disk_mask(u_stack, v_stack, 12)),  # tabletop stacked bowl must NOT be filtered!
        NS(color="white", mask=_disk_mask(u_t, v_t, 10)),
    ]
    targets = estimate_tabletop_targets(cands, placed={"gray": ["slot/gray/0"]})
    assert [t.color for t in targets] == ["gray", "white"]


def test_retry_deferral_switches_to_other_cup_after_failed_pick():
    u_a, v_a = project_point(6.95, 2.90, L.TABLE_Z + 0.075)
    u_b, v_b = project_point(7.25, 2.98, L.TABLE_Z + 0.075)

    class TwoCupDetector:
        def candidates(self, rgb):
            return [
                NS(color="orange", mask=_disk_mask(u_a, v_a, 10)),
                NS(color="white", mask=_disk_mask(u_b, v_b, 10)),
            ]

    cfg = SwitchConfig(confirm_frames=2, min_pick_steps=2, max_pick_steps=5)
    ctrl = OnlineRGBController(TwoCupDetector(), mode="dp", mask_enabled=True, switch_cfg=cfg)
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)

    ctrl.step(0, rgb, (7.0, 2.75, 0.95), 0.056)
    first_color = ctrl.active.color
    sw_before = len(ctrl.switches)
    # Trigger pick timeout -> must enter recover_empty WITHOUT logging a ghost switch!
    for s in range(1, 7):
        ctrl.step(s, rgb, (7.0, 2.75, 0.95), 0.056)
    assert ctrl.recoveries == 1
    assert ctrl.action_mode == "recover_empty"
    assert ctrl.active is None
    assert len(ctrl.switches) == sw_before  # zero ghost switch before recovery completes!

    # After physical recovery completes, fresh-frame scan selects the OTHER cup once!
    ctrl.notify_recovery_complete()
    _, txt_next, sw_next = ctrl.step(7, rgb, (7.0, 2.75, 0.95), 0.056)
    assert sw_next is True and txt_next == "Pick the cup."
    assert ctrl.active is not None
    assert ctrl.active.color != first_color
    assert len(ctrl.switches) == sw_before + 1


def test_tumbled_bowl_ignored_after_4_placed():
    # A tumbled gray bowl resting on the right side of green_basket floor (u~470, v~258)
    cands = [NS(color="gray", mask=_disk_mask(470, 258, 12))]
    targets = estimate_tabletop_targets(cands, placed={"gray": ["slot/gray/0"] * 4})
    assert targets == []


def test_switch_config_fast_pick_timeout():
    assert SwitchConfig().max_pick_steps == 170


# === P0-A Regression Tests: Place Outcomes, Visual Verification & No Bogus Command ===


def test_p0a_place_timeout_while_holding_does_not_commit_or_drop():
    # Exact regression from review work order: hand outside basket, 7 mm grip, timeout reached!
    c = OnlineRGBController(NS(candidates=lambda image: []))
    c.active = DetectedTarget(
        "white_det0", "white", "cup", np.ones((480, 640), bool), 300, 260, 7.0, 3.0, 0.093, track_id="trk_w0"
    )
    c._locked_slot = "slot/white/3"
    c._locked_level = 0
    c.active_cue = Cue("Pick the cup.", "white_det0", "white_det0", "slot/white/3", 0)
    c._enter_place(0)
    c._stage_steps = c.cfg.max_place_steps

    _, txt, sw = c.step(260, np.zeros((480, 640, 3), np.uint8), (7.0, 3.0, 1.1), 0.007)
    assert not c.placed.get("white"), "Timeout while holding MUST NEVER commit to placed!"
    assert c.held is True, "Must keep holding when fingers are still closed on object!"
    assert c.active_cue is not None and c.active_cue.slot == "slot/white/3"
    assert c.action_mode == "recover_holding"
    assert txt == "" and sw is True
    assert c.place_outcomes["timeout_holding"] == 1
    assert c.unconfirmed_commits == 0

    # After holding recovery, controller resumes the SAME Place the cup. target without dropping!
    c.notify_recovery_complete()
    _, txt2, _ = c.step(261, np.zeros((480, 640, 3), np.uint8), (7.0, 3.0, 1.1), 0.007)
    assert txt2 == "Place the cup."
    assert c.active_cue.slot == "slot/white/3"
    assert not c.placed.get("white")


def test_p0a_uncertain_place_defers_until_clear_rgb_then_commits_once():
    u_cup, v_cup = project_point(7.10, 2.95, L.TABLE_Z + 0.075)
    wx, wy = SLOTS["slot/white/3"]
    u_dst, v_dst = project_point(wx, wy, L.BASKET_FLOOR_Z + 0.075)
    state = {"on_table": True, "visible_in_basket": False}

    class OccludedThenClearDetector:
        def candidates(self, rgb):
            out = []
            if state["on_table"]:
                out.append(NS(color="white", mask=_disk_mask(u_cup, v_cup, 10)))
            if state["visible_in_basket"]:
                out.append(NS(color="white", mask=_disk_mask(u_dst, v_dst, 10)))
            return out

    cfg = SwitchConfig(confirm_frames=2, min_pick_steps=2, min_place_steps=2, pending_place_wait_frames=3)
    ctrl = OnlineRGBController(OccludedThenClearDetector(), switch_cfg=cfg)
    rgb_bg = np.full((480, 640, 3), 120, dtype=np.uint8)

    ctrl.step(0, rgb_bg, (7.0, 2.75, 0.95), 0.056)
    for s in (1, 2, 3):
        ctrl.step(s, rgb_bg, (7.10, 2.95, L.TABLE_Z + 0.31), 0.006)
    assert ctrl.held is True
    state["on_table"] = False

    # Release over basket, BUT destination is occluded (no RGB change & no candidate yet) -> MUST defer, NOT commit!
    for s in (4, 5, 6):
        _, txt, _ = ctrl.step(s, rgb_bg, (wx, wy, L.TABLE_Z + 0.32), 0.056)
    assert not ctrl.placed.get("white")
    assert ctrl.action_mode == "recover_empty"
    assert ctrl.place_outcomes["uncertain"] == 1
    assert txt == ""

    # After retracting out of the way, fresh clear view shows the white cup in slot/white/3 -> commits ONCE!
    ctrl.notify_recovery_complete()
    state["visible_in_basket"] = True
    ctrl.step(7, rgb_bg, (7.0, 2.75, 0.95), 0.056)
    assert ctrl.placed.get("white") == ["slot/white/3"]
    assert ctrl.place_outcomes["confirmed"] == 1


def test_p0a_same_color_bowl_stacking_does_not_falsely_commit_without_layer_change():
    gx, gy = SLOTS["slot/gray/0"]
    u_lvl0, v_lvl0 = project_point(gx, gy, L.BASKET_FLOOR_Z + 0.043)
    u_lvl1, v_lvl1 = project_point(gx, gy, L.BASKET_FLOOR_Z + 0.043 + L.BOWL_STACK_STEP)
    state = {"has_lvl1": False}

    class StackDetector:
        def candidates(self, rgb):
            if state["has_lvl1"]:
                return [NS(color="gray", mask=_disk_mask(u_lvl1, v_lvl1, 12))]
            return [NS(color="gray", mask=_disk_mask(u_lvl0, v_lvl0, 12))]

    cfg = SwitchConfig(confirm_frames=2, min_pick_steps=2, min_place_steps=2, pending_place_wait_frames=2)
    ctrl = OnlineRGBController(StackDetector(), switch_cfg=cfg)
    ctrl.placed["gray"] = ["slot/gray/0"]  # Level 0 already placed

    rgb_pre = np.full((480, 640, 3), 120, dtype=np.uint8)
    rgb_pre[_disk_mask(u_lvl0, v_lvl0, 12)] = (110, 110, 110)

    ctrl.active = DetectedTarget("g1", "gray", "bowl", _disk_mask(300, 280, 12), 300, 280, 6.9, 2.95, 0.055, track_id="trk_g1")
    ctrl._locked_slot = "slot/gray/0"
    ctrl._locked_level = 1
    ctrl.active_cue = Cue("Pick the bowl.", "g1", "g1", "slot/gray/0", 1)
    ctrl._enter_place(0, rgb_pre, L.TABLE_Z + 0.31, 0.006)
    assert ctrl.active_cue.text == "Stack the bowl."

    # Release over green basket, but image still only shows level 0 (no level-1 rim!) -> must NOT commit level 1!
    for s in (1, 2, 3, 4):
        ctrl.step(s, rgb_pre, (gx, gy, L.TABLE_Z + 0.32), 0.056)
    assert len(ctrl.placed["gray"]) == 1  # still 1, NOT 2!
    assert ctrl.action_mode == "recover_empty"

    # Timeout while holding on stack must also never increment bowl stack layer!
    ctrl.reset()
    ctrl.placed["gray"] = ["slot/gray/0"]
    ctrl.active = DetectedTarget("g1", "gray", "bowl", _disk_mask(300, 280, 12), 300, 280, 6.9, 2.95, 0.055, track_id="trk_g1")
    ctrl._locked_slot = "slot/gray/0"
    ctrl._locked_level = 1
    ctrl.active_cue = Cue("Pick the bowl.", "g1", "g1", "slot/gray/0", 1)
    ctrl._enter_place(0, rgb_pre, L.TABLE_Z + 0.31, 0.006)
    ctrl._stage_steps = ctrl.cfg.max_place_steps
    ctrl.step(260, rgb_pre, (gx, gy, L.TABLE_Z + 0.20), 0.006)
    assert len(ctrl.placed["gray"]) == 1

    # Now confirm level 1 DOES commit when elevated rim actually appears!
    ctrl.reset()
    ctrl.placed["gray"] = ["slot/gray/0"]
    ctrl.active = DetectedTarget("g1", "gray", "bowl", _disk_mask(300, 280, 12), 300, 280, 6.9, 2.95, 0.055, track_id="trk_g1")
    ctrl._locked_slot = "slot/gray/0"
    ctrl._locked_level = 1
    ctrl.active_cue = Cue("Pick the bowl.", "g1", "g1", "slot/gray/0", 1)
    ctrl._enter_place(0, rgb_pre, L.TABLE_Z + 0.31, 0.006)
    state["has_lvl1"] = True
    rgb_post = rgb_pre.copy()
    rgb_post[_disk_mask(u_lvl1, v_lvl1, 12)] = (155, 155, 155)
    for s in (1, 2, 3, 4):
        ctrl.step(s, rgb_post, (gx, gy, L.TABLE_Z + 0.32), 0.056)
    assert len(ctrl.placed["gray"]) == 2


def test_p0a_empty_table_never_emits_pick_bowl_and_low_occluded_never_marks_done():
    ctrl = OnlineRGBController(NS(candidates=lambda rgb: []))
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
    # 15 occluded / low-altitude frames (ee_z < clear_view_z_m) -> NEVER emit "Pick the bowl." and NEVER mark done!
    for s in range(15):
        _, txt, _ = ctrl.step(s, rgb, (7.0, 2.90, L.TABLE_Z + 0.14), 0.056)
        assert txt == ""
        assert ctrl.action_mode == "noop"
        assert not ctrl.done
    # 12 clean high-view empty frames -> still never emits "Pick the bowl.", cleanly finishes done=True!
    for s in range(15, 27):
        _, txt, _ = ctrl.step(s, rgb, (7.0, 2.75, L.TABLE_Z + 0.32), 0.056)
        assert txt == ""
    assert ctrl.done is True


# === P0-B Regression Tests: Canonical Cup Slot Parity & Unknown-Count Online Handling ===


def test_p0b_cup_slot_parity_all_8_color_count_combinations():
    expected = {
        ("white", 1): (3,),
        ("white", 2): (2, 3),
        ("white", 3): (1, 2, 3),
        ("white", 4): (0, 1, 2, 3),
        ("orange", 1): (0,),
        ("orange", 2): (0, 1),
        ("orange", 3): (0, 1, 2),
        ("orange", 4): (1, 0, 2, 3),
    }
    for (color, count), exp_cols in expected.items():
        # 1. Shared helper matches exact training table
        assert cup_slot_columns(color, count) == exp_cols
        # 2. Demonstration Episode matches exact training table
        items = [Item(f"{color}_{i}", color, 7.0 + 0.08 * i, 2.95, 0) for i in range(count)]
        ep = Episode(
            items,
            mode="dp",
            outer_white_first=True,
            space_white_pair=False,
            white_rightward=True,
            full_row_outward=False,
            orange_row_outward=True,
        )
        ep_cols = []
        for _ in range(count):
            c_pick = ep.cue()
            ep_cols.append(int(c_pick.slot.rsplit("/", 1)[1]))
            ep.confirm_pick(c_pick.uid)
            c_place = ep.cue()
            assert c_place.slot == c_pick.slot
            ep.confirm_place(c_place.uid, c_place.slot, c_place.level, True)
        assert tuple(ep_cols) == exp_cols

        # 3. OnlineRGBController (zero GT counts!) matches exact training table across all 8 combos
        coords = [(6.85 + 0.11 * i, 2.95) for i in range(count)]
        remaining = list(range(count))

        class CountCupDetector:
            def candidates(self, rgb):
                return [
                    NS(color=color, mask=_disk_mask(*project_point(*coords[i], L.TABLE_Z + 0.075), 9))
                    for i in remaining
                ]

        ctrl = OnlineRGBController(CountCupDetector())
        rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
        ctrl_cols = []
        for step_k in range(count):
            ctrl.step(step_k * 10, rgb, (7.0, 2.75, 0.95), 0.056)
            assert ctrl.active_cue is not None
            assigned_slot = ctrl.active_cue.slot
            ctrl_cols.append(int(assigned_slot.rsplit("/", 1)[1]))
            # Lock slot across Pick -> Place
            ctrl._enter_place(step_k * 10 + 1, rgb, L.TABLE_Z + 0.31, 0.006)
            assert ctrl.active_cue.slot == assigned_slot
            # Confirm placement cleanly
            ctrl._commit_placed(step_k * 10 + 2, color, "cup", assigned_slot, 0, ctrl.active.track_id, 1.0, 0.056, evidence=("confirmed", {"cand_hit": True}))
            ctrl._clear_active_for_recovery("noop", "place_confirmed")
            remaining.pop(0)
        assert tuple(ctrl_cols) == exp_cols


def test_p0b_late_cup_transient_miss_and_5th_cup_overflow_guard():
    # Start seeing only 1 white cup -> places in slot/white/3.
    # Later a 2nd white cup becomes visible for 2 stable scans -> gets slot/white/2 without overwriting 3!
    # A 1-frame transient miss or 5th spurious cup must NEVER shrink or overflow!
    p0 = project_point(6.90, 2.95, L.TABLE_Z + 0.075)
    p1 = project_point(7.15, 2.95, L.TABLE_Z + 0.075)
    p_extra = project_point(7.30, 2.95, L.TABLE_Z + 0.075)
    visible = {"pts": [p0]}

    class DynamicDetector:
        def candidates(self, rgb):
            return [NS(color="white", mask=_disk_mask(*pt, 9)) for pt in visible["pts"]]

    ctrl = OnlineRGBController(DynamicDetector())
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)

    ctrl.step(0, rgb, (7.0, 2.75, 0.95), 0.056)
    assert ctrl.active_cue.slot == "slot/white/3"
    # Commit slot/white/3
    ctrl._commit_placed(1, "white", "cup", "slot/white/3", 0, ctrl.active.track_id, 1.0, 0.056, evidence=("confirmed", {"cand_hit": True}))
    ctrl._clear_active_for_recovery("noop", "place_confirmed")

    # Late-appearing 2nd white cup (1-frame transient spike doesn't inflate yet; 2nd scan confirms count=2 -> slot/white/2)
    visible["pts"] = [p1]
    ctrl.step(2, rgb, (7.0, 2.75, 0.95), 0.056)
    assert ctrl.active_cue.slot != "slot/white/3", "Already-confirmed slot/white/3 MUST NEVER be overwritten!"
    # Simulate all 4 white slots confirmed -> spurious 5th cup must NEVER overwrite slot 3!
    ctrl.placed["white"] = ["slot/white/0", "slot/white/1", "slot/white/2", "slot/white/3"]
    assert ctrl._next_slot_and_level("white") == (None, -1)
    # Same for 5th bowl: must NEVER add a 5th stack layer!
    ctrl.placed["black"] = ["slot/black/0"] * 4
    assert ctrl._next_slot_and_level("black") == (None, -1)
    ctrl._clear_active_for_recovery("noop", "test")
    visible["pts"] = [p_extra]
    _, txt5, _ = ctrl.step(3, rgb, (7.0, 2.75, 0.95), 0.056)
    assert txt5 == "" and ctrl.action_mode == "noop"


# === P1 Regression Tests: Bowl Layer Isolation, Consecutive Failure Deferral & Events Log ===


def test_p1_bowl_layer_exposure_does_not_inherit_upper_failures():
    u_top, v_top = project_point(6.95, 2.95, L.TABLE_Z + 0.043 + 2 * L.BOWL_STACK_STEP)
    u_mid, v_mid = project_point(6.95, 2.95, L.TABLE_Z + 0.043 + 1 * L.BOWL_STACK_STEP)
    state = {"lvl": 2}

    class StackLayerDetector:
        def candidates(self, rgb):
            u, v = (u_top, v_top) if state["lvl"] == 2 else (u_mid, v_mid)
            return [NS(color="gray", mask=_disk_mask(u, v, 12))]

    cfg = SwitchConfig(confirm_frames=2, min_pick_steps=2, max_pick_steps=4)
    ctrl = OnlineRGBController(StackLayerDetector(), switch_cfg=cfg)
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)

    # Top bowl fails once
    ctrl.step(0, rgb, (7.0, 2.75, 0.95), 0.056)
    top_tid = ctrl.active.track_id
    for s in range(1, 6):
        ctrl.step(s, rgb, (7.0, 2.75, 0.95), 0.056)
    assert ctrl.tracks[top_tid].total_fails == 1

    # Now suppose top bowl is removed and lower same-color bowl is exposed at level 1!
    ctrl.notify_recovery_complete()
    state["lvl"] = 1
    ctrl.step(6, rgb, (7.0, 2.75, 0.95), 0.056)
    mid_tid = ctrl.active.track_id
    assert mid_tid != top_tid, "Exposed lower bowl MUST get a brand-new track_id!"
    assert ctrl.tracks[mid_tid].total_fails == 0
    assert ctrl.tracks[mid_tid].consec_fails == 0


def test_p1_last_object_relocalize_and_events_schema():
    u_c, v_c = project_point(7.05, 2.95, L.TABLE_Z + 0.075)
    cfg = SwitchConfig(confirm_frames=2, min_pick_steps=2, max_pick_steps=4)
    ctrl = OnlineRGBController(NS(candidates=lambda rgb: [NS(color="orange", mask=_disk_mask(u_c, v_c, 9))]), switch_cfg=cfg)
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)

    # Fail twice on the only remaining object -> on 3rd acquisition must relocalize cleanly (not lock out / not done!)
    step = 0
    for _ in range(2):
        ctrl.step(step, rgb, (7.0, 2.75, 0.95), 0.056)
        step += 1
        while ctrl.action_mode == "policy":
            ctrl.step(step, rgb, (7.0, 2.75, 0.95), 0.056)
            step += 1
        assert ctrl.action_mode == "recover_empty"
        ctrl.notify_recovery_complete()

    ctrl.step(step, rgb, (7.0, 2.75, 0.95), 0.056)
    assert ctrl.active is not None and not ctrl.done
    assert ctrl.last_event is not None
    assert ctrl.last_event["selection_reason"] == "last_object_relocalize"
    # Verify structured P1-4 diagnostic fields exist on emitted events
    required_keys = {
        "step", "event", "track_id", "text", "slot", "level", "n_candidates",
        "selection_branch", "selection_reason", "finger_opening_m", "ee_z",
        "mask_valid", "cache_reset_reason", "recovery_reason", "place_outcome",
        "committed", "action_mode",
    }
    assert required_keys.issubset(set(ctrl.last_event.keys()))


def test_p0a_foreground_occluded_basket_slot_requires_positive_evidence():
    # Tabletop orange cup picked -> placed into slot/orange/0, which is physically hidden behind
    # a tall foreground tabletop black bowl stack in front RGB!
    ox, oy = SLOTS["slot/orange/0"]
    u_dst, v_dst = project_point(ox, oy, L.BASKET_FLOOR_Z + 0.075)
    # Place a tall foreground tabletop black bowl right in front of slot/orange/0 in image space
    fg_x, fg_y = ox + 0.01, 2.94
    u_fg, v_fg = project_point(fg_x, fg_y, L.TABLE_Z + 0.043 + 2 * L.BOWL_STACK_STEP)
    u_cup, v_cup = project_point(7.22, 2.95, L.TABLE_Z + 0.075)

    state = {"cup_on_table": True, "has_fg_stack": True}

    class OccludedSlotDetector:
        def candidates(self, rgb):
            out = []
            if state["has_fg_stack"]:
                out.append(NS(color="black", mask=_disk_mask(u_fg, v_fg, 14)))
            if state["cup_on_table"]:
                out.append(NS(color="orange", mask=_disk_mask(u_cup, v_cup, 10)))
            return out

    cfg = SwitchConfig(confirm_frames=2, min_pick_steps=2, min_place_steps=2, pending_place_wait_frames=2)
    ctrl = OnlineRGBController(OccludedSlotDetector(), switch_cfg=cfg)
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)

    # Manually enter Place for the orange cup (targeting slot/orange/0)
    ctrl.active = DetectedTarget("o0", "orange", "cup", _disk_mask(u_cup, v_cup, 10), u_cup, v_cup, 7.22, 2.95, 0.093, track_id="trk_o0")
    ctrl._locked_slot = "slot/orange/0"
    ctrl._locked_level = 0
    ctrl.active_cue = Cue("Pick the cup.", "o0", "o0", "slot/orange/0", 0)
    ctrl._enter_place(0, rgb, L.TABLE_Z + 0.31, 0.006)
    state["cup_on_table"] = False

    # Clean release + retreat over red_basket -> enters PendingPlace
    for s in (1, 2, 3, 4):
        ctrl.step(s, rgb, (ox, oy, L.TABLE_Z + 0.32), 0.056)
    assert ctrl.action_mode == "recover_empty"
    assert not ctrl.placed.get("orange")

    ctrl.notify_recovery_complete()
    for i in (5, 6):
        ctrl.step(i, rgb, (7.0, 2.75, 1.1), 0.056)
    assert not ctrl.placed.get("orange")
    assert "slot/orange/0" in ctrl._reserved
    assert ctrl._next_slot_and_level("orange")[0] != "slot/orange/0"
    ctrl.detector = NS(candidates=lambda _: [NS(color="orange", mask=_disk_mask(u_dst, v_dst, 10))])
    ctrl._acquire_pick(rgb, 7, 1.1, .056)
    assert ctrl.placed["orange"] == ["slot/orange/0"]
    assert not ctrl._reserved


def test_p0a_basket_exit_retreat_after_opening_does_not_false_drop():
    ox, oy = SLOTS["slot/orange/0"]
    u_dst, v_dst = project_point(ox, oy, L.BASKET_FLOOR_Z + 0.075)
    u_cup, v_cup = project_point(7.20, 2.95, L.TABLE_Z + 0.075)
    state = {"placed_vis": False}

    class RetreatDetector:
        def candidates(self, rgb):
            return [NS(color="orange", mask=_disk_mask(u_dst, v_dst, 10))] if state["placed_vis"] else []

    cfg = SwitchConfig(confirm_frames=2, min_pick_steps=2, min_place_steps=18)
    ctrl = OnlineRGBController(RetreatDetector(), switch_cfg=cfg)
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
    ctrl.active = DetectedTarget("o0", "orange", "cup", _disk_mask(u_cup, v_cup, 10), u_cup, v_cup, 7.20, 2.95, 0.093, track_id="trk_o0")
    ctrl._locked_slot = "slot/orange/0"
    ctrl._locked_level = 0
    ctrl.active_cue = Cue("Pick the cup.", "o0", "o0", "slot/orange/0", 0)
    ctrl._enter_place(0, rgb, L.TABLE_Z + 0.31, 0.006)

    # Carry over basket for 15 steps, then open gripper inside basket for 3 steps, then retreat slightly outside basket!
    for s in range(1, 16):
        ctrl.step(s, rgb, (ox, oy, L.TABLE_Z + 0.24), 0.006)
    state["placed_vis"] = True
    for s in range(16, 19):
        ctrl.step(s, rgb, (ox, oy, L.TABLE_Z + 0.24), 0.056)
    # Retreat back toward home (just outside red_basket XY box) at high Z -> MUST confirm, NOT false-drop!
    for s in range(19, 23):
        ctrl.step(s, rgb, (7.00, 2.88, L.TABLE_Z + 0.31), 0.056)
    assert ctrl.place_outcomes["dropped"] == 0
    assert ctrl.placed.get("orange") == ["slot/orange/0"]


def test_p1_mid_air_empty_closed_dead_zone_recovers_before_timeout():
    u_c, v_c = project_point(7.05, 2.95, L.TABLE_Z + 0.075)
    cfg = SwitchConfig(confirm_frames=2, min_pick_steps=5, max_pick_steps=170, low_empty_confirm_frames=10)
    ctrl = OnlineRGBController(NS(candidates=lambda rgb: [NS(color="white", mask=_disk_mask(u_c, v_c, 9))]), switch_cfg=cfg)
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
    ctrl.step(0, rgb, (7.0, 2.75, 0.95), 0.056)
    # Hover at z = 0.98 m (formerly dead zone between TABLE_Z+0.22=0.929 and pick_lift_z+0.03=1.024) with empty 0.0002 m fingers!
    for s in range(1, 60):
        ctrl.step(s, rgb, (7.05, 2.95, 0.98), 0.0002)
        if ctrl.recoveries > 0:
            break
    assert ctrl.recoveries == 1
    assert s < 50
    assert ctrl.last_event["recovery_reason"] == "pick_low_empty"


def _timeout_fixture():
    rgb = np.full((480,640,3),120,np.uint8)
    c = OnlineRGBController(NS(candidates=lambda _: []))
    u,v = project_point(7.22,2.95,L.TABLE_Z+.075)
    c.active = DetectedTarget('o','orange','cup',_disk_mask(u,v,10),u,v,7.22,2.95,.093,track_id='t')
    c._locked_slot='slot/orange/0'
    c._locked_level=0
    c.active_cue=Cue('Pick the cup.','o','o',c._locked_slot,0)
    c._enter_place(0,rgb,1.1,.006)
    return c, rgb


def test_observed_pick_timeouts_preserve_slot_and_bound_requery():
    for step, width, z in [(3809, .00662, .9034), (6332, .00532, .9167)]:
        c, rgb = _timeout_fixture()
        c.held = False
        c.active.color, c.active.kind = 'gray', 'bowl'
        c._locked_slot = 'slot/gray/0'
        c.active_cue = Cue('Pick the bowl.', 'o', 'o', c._locked_slot, 0)
        for attempt in range(2):
            c._stage_steps = c.cfg.max_pick_steps + 25 * attempt
            _, text, switched = c.step(step + attempt * 29, rgb, (7., 3., z), width)
            assert switched and not text and not c.held and not c.done
            assert c._locked_slot == 'slot/gray/0' and c.active.track_id == 't'
            if not attempt:
                assert c.action_mode == 'recover_holding'
                c.notify_recovery_complete()
                assert c.action_mode == 'policy'
        assert c.stop_reason == 'pick_unresolved_grip' and c.action_mode == 'noop'


def test_place_timeout_exhaustion_does_not_open_gripper():
    c, rgb = _timeout_fixture()
    for j in range(3):
        c._stage_steps = c.cfg.max_place_steps
        c.step(260 * (j + 1), rgb, (7., 3., 1.1), .007)
        assert c.held and not c.done and c.action_mode != 'recover_empty'
        c.notify_recovery_complete()
    assert c.stop_reason == 'place_timeout_failed'


def test_interrupted_release_cannot_latch():
    c, rgb = _timeout_fixture()
    c._stage_steps = 36
    for i, width in enumerate([.056, .007, .056]):
        c.step(36 + i, rgb, (*SLOTS['slot/orange/0'], 1.1), width)
    assert c._opened_over_basket_frames == 1


def test_single_cup_spike_and_unverified_commit_rejected():
    c = OnlineRGBController(NS(candidates=lambda _: []))
    for n in (1, 2, 1):
        c._update_online_cup_counts([NS(color='white')] * n)
    assert c._est_cup_total['white'] == 1
    c._commit_placed(1, 'white', 'cup', 'slot/white/0', 0, 't', 1., .056, evidence=('uncertain', {}))
    assert c.unconfirmed_commits == 1 and not c.placed.get('white')


def test_missing_known_cup_blocks_empty_table_claim():
    _, rgb = _timeout_fixture()
    u, v = project_point(7.22, 2.95, L.TABLE_Z + .075)
    c = OnlineRGBController(NS(candidates=lambda _: [NS(color='orange', mask=_disk_mask(u, v, 10))]))
    c.prime_inventory(rgb, rgb.copy())
    c.detector = NS(candidates=lambda _: [])
    for i in range(12):
        c.step(i, rgb, (7., 3., 1.1), .056)
    assert not c.done and c.stop_reason == 'unresolved_inventory'


def test_seed50318_progress_finishes_chunk_or_stops_without_opening():
    for finishes in (False, True):
        c, rgb = _timeout_fixture()
        c.mask_enabled = False
        c.held = False
        c.active.color, c.active.kind = "gray", "bowl"
        c._locked_slot = "slot/gray/0"
        c.active_cue = Cue("Pick the bowl.", "o", "o", c._locked_slot, 0)
        c._stage_steps = c.cfg.max_pick_steps
        c.step(2534, rgb, (7., 3., .8611), .00891)
        assert c.action_mode == "recover_holding"
        c.notify_recovery_complete()
        for i in range(26):
            _, text, switched = c.step(2538 + i, rgb, (7., 3., .8611 + .1224*i/25), .00747)
        assert not switched and text == "Pick the bowl." and not c.stop_reason
        assert c._stage_steps == c.cfg.max_pick_steps + 26
        for i in range(25):
            c.step(2564 + i, rgb, (7., 3., 1.06 if finishes else .9835), .00747)
            if c.held or c.stop_reason:
                break
        assert c.held == finishes
        assert c.stop_reason == ("" if finishes else "pick_unresolved_grip")
        assert c.action_mode != "recover_empty" and c.recoveries == 1


def _first_pass_cup():
    u, v = project_point(7.22, 2.95, L.TABLE_Z + .075)
    cand = NS(color="orange", mask=_disk_mask(u, v, 10))
    ctrl = OnlineRGBController(NS(candidates=lambda _: [cand]), first_pass=True, mask_enabled=False)
    return ctrl, np.full((480, 640, 3), 120, np.uint8)


def test_first_pass_blocks_third_identical_attempt_even_if_track_changes():
    ctrl, rgb = _first_pass_cup()
    for i in range(2):
        ctrl.step(i*200, rgb, (7., 3., 1.1), .056)
        assert ctrl.active and ctrl._retry_site == bool(i)
        ctrl._stage_steps = ctrl.cfg.max_pick_steps
        ctrl.step(i*200+170, rgb, (7., 3., 1.1), .056)
        ctrl.notify_recovery_complete()
        ctrl.tracks.clear()
    for step in range(400, 412):
        _, text, _ = ctrl.step(step, rgb, (7., 3., 1.1), .056)
        assert not text
    assert ctrl.stop_reason == "unchanged_grasp_sites" and not ctrl.done


def test_first_pass_allows_new_layer_and_changed_clearance():
    ctrl, rgb = _first_pass_cup()
    ctrl.step(0, rgb, (7., 3., 1.1), .056)
    t = ctrl.active
    other = NS(est_x=t.est_x + .09, est_y=t.est_y)
    ctrl._failed_sites = [(t.color, t.est_level, t.u, t.v, 1)] * 2
    assert ctrl._site_failures(t, [t, other]) == 2
    assert ctrl._site_failures(t, [t]) == 0
    t.est_level += 1
    assert ctrl._site_failures(t, [t, other]) == 0


def test_first_pass_near_refresh_only_while_open_and_bounded():
    ctrl, rgb = _first_pass_cup()
    ctrl.step(0, rgb, (7., 3., 1.1), .056)
    ctrl._stage_steps = 65
    xyz = (ctrl.active.est_x, ctrl.active.est_y, L.TABLE_Z+.22)
    assert not ctrl.step(65, rgb, (7., 3., 1.1), .056)[2]
    assert not ctrl.step(66, rgb, xyz, .012)[2]
    assert [i for i in range(67, 100) if ctrl.step(i, rgb, xyz, .056)[2]] == [67, 77, 87]
    assert ctrl.active_cue.text == "Pick the cup."


@pytest.mark.parametrize("lost", [False, True])
def test_first_pass_cup_settles_in_background(lost):
    ctrl, rgb = _first_pass_cup()
    slot = "slot/orange/0"
    detail = dict(pu=289., pv=251., color_frac=.868, cand_hit=False)
    ctrl._commit_placed(4046, "orange", "cup", slot, 0, "old", 1., .056,
                        evidence=("confirmed", detail))
    assert not ctrl.placed["orange"] and ctrl._next_slot_and_level("orange")[0] != slot
    for k in range(1, 17):
        rgb[235:267,271:307] = (220, 130, 30)
        if lost and k >= 10:
            rgb[235:267,271:288] = 120
        _, text, _ = ctrl.step(4046+k, rgb, (7., 3., 1.1), .056)
        assert text == "Pick the cup."
        if k < 16:
            assert not ctrl.placed["orange"]
    assert (slot in ctrl._unstable_slots) == lost
    assert (slot in ctrl.placed["orange"]) != lost
    assert ctrl.active_cue.slot != slot


def test_stack_clearance_seed50318_keeps_obstacles_and_releases_cup():
    # Reconstructed from the recorded front view around step 1742.
    cands = [NS(color="white", mask=_disk_mask(330, 273, 10)),
             NS(color="black", mask=_disk_mask(267, 238, 12))]
    ctrl = OnlineRGBController(NS(candidates=lambda _: cands), stack_clearance=True)
    rgb = np.zeros((480, 640, 3), np.uint8)
    assert ctrl._acquire_pick(rgb, 1742, 1.03, .056)
    assert ctrl.active.kind == "bowl" and len(ctrl.last_targets) == 2
    assert ctrl.events[0]["event"] == "defer_near_stack"
    assert ctrl.events[0]["blocker"] == ctrl.active.track_id
    assert ctrl.events[0]["separation_m"] == pytest.approx(.125, abs=.003)
    ctrl._clear_active_for_recovery("noop", "test")
    cands.pop()
    assert ctrl._acquire_pick(rgb, 1743, 1.03, .056)
    assert ctrl.active.kind == "cup"


@pytest.mark.parametrize("level,distance,blocked", [(1, .10, False), (2, .125, True), (3, .15, False)])
def test_stack_clearance_requires_tall_and_near(level, distance, blocked):
    cup = NS(kind="cup", est_x=0., est_y=0.)
    bowl = NS(kind="bowl", est_x=distance, est_y=0., est_level=level)
    assert (OnlineRGBController._stack_blocker(cup, [cup, bowl]) is bowl) == blocked
    assert OnlineRGBController._stack_blocker(bowl, [cup, bowl]) is None


@pytest.mark.parametrize("case", ["match", "narrow", "absent", "white", "ambiguous", "brief", "disabled", "full"])
def test_lift_mismatch_needs_consistent_source_wrist_and_width(case):
    cup = NS(color="white", mask=_disk_mask(328, 273))
    bowl = NS(color="gray", mask=_disk_mask(280, 282))
    ctrl = OnlineRGBController(NS(candidates=lambda _: [] if case == "absent" else [cup]),
                               verify_grip=case != "disabled", mask_enabled=False)
    targets = estimate_tabletop_targets([cup, bowl], {})
    ctrl.active = targets[0]
    ctrl.last_targets = targets + ([targets[1]] if case == "ambiguous" else [])
    ctrl._locked_slot = "slot/white/3"
    ctrl.active_cue = Cue("Pick the cup.", "w", "w", ctrl._locked_slot, 0)
    ctrl._stage_steps = 100
    ctrl.placed["gray"] = ["slot/gray/0"] * (4 if case == "full" else 1)
    front = np.full((480, 640, 3), 120, np.uint8)
    for i in range(4):
        wrist = np.full_like(front, 230 if case == "white" or (case == "brief" and i < 2) else 120)
        _, text, switched = ctrl.step(3527+i, front, (7., 3., 1.06),
                                      .0052 if case == "narrow" else .00727, wrist_rgb=wrist)
    assert switched and not ctrl.placed.get("white")
    if case == "full":
        assert ctrl.stop_reason and not text and ctrl.action_mode == "noop"
    elif case == "match":
        assert text == "Stack the bowl." and ctrl.active_cue.slot == "slot/gray/0"
        assert ctrl.active_cue.level == 1 and ctrl.active is targets[1]
    else:
        assert text == "Place the cup." and ctrl.active_cue.slot == "slot/white/3"


@pytest.mark.parametrize("case", ["match", "wide", "dark", "still_there", "moved", "ambiguous", "short", "disabled"])
def test_black_bowl_white_cup_mismatch(case):
    cup = NS(color="white", mask=_disk_mask(500, 274))
    bowl = NS(color="black", mask=_disk_mask(439, 267))
    ctrl = OnlineRGBController(NS(candidates=lambda _: [cup] if case == "still_there" else []),
                               verify_grip=case != "disabled", mask_enabled=False)
    targets = estimate_tabletop_targets([bowl, cup], {})
    ctrl.active = targets[0]
    ctrl.last_targets = targets + ([targets[1]] if case == "ambiguous" else [])
    ctrl.active_cue = Cue("Pick the bowl.", "b", "b", "slot/black/0", 1)
    ctrl._locked_slot, ctrl._locked_level = "slot/black/0", 1
    ctrl._stage_steps = 100
    ctrl.placed["black"] = ["slot/black/0"]
    rgb = np.full((480, 640, 3), 125, np.uint8)
    if case != "moved":
        rgb[bowl.mask] = 30
    for i in range(4):
        wrist = np.full_like(rgb, 35)
        if case != "dark" and (case != "short" or i >= 2):
            wrist[334:430, 170:280] = 175
        _, text, switched = ctrl.step(827+i, rgb, (7., 3., 1.05),
                                      .007 if case == "wide" else .00522, wrist_rgb=wrist)
    assert switched and ctrl.held and ctrl.placed["black"] == ["slot/black/0"]
    if case == "match":
        assert text == "Place the cup." and ctrl.active is targets[1]
        assert ctrl.active_cue.slot.startswith("slot/white/") and ctrl.active_cue.level == 0
        assert [e["event"] for e in ctrl.events][-2:] == ["grasp_reassigned", "enter_place"]
    else:
        assert text == "Stack the bowl." and ctrl.active is targets[0]


@pytest.mark.parametrize("case", ["shift", "old", "brief", "red", "ambiguous", "reserved", "occluded"])
def test_uncertain_orange_release_protects_neighbor_without_commit(case):
    from color16.closed_loop import PendingPlace
    ctrl = OnlineRGBController(NS(candidates=lambda _: []), mask_enabled=False)
    ctrl._est_cup_total["orange"] = 4
    pre = np.full((480, 640, 3), 120, np.uint8)
    post = pre.copy()
    post[240:254, 275:304] = (205, 130, 55 if case != "red" else 125)
    if case == "old":
        pre[:] = post
    if case == "ambiguous":
        post[240:254, 180:206] = (205, 130, 55)
    if case == "occluded":
        ctrl.detector = NS(candidates=lambda _: [NS(color="black", mask=_disk_mask(289, 271))])
    cue = Cue("Place the cup.", "slot/orange/1", "t", "slot/orange/1", 0)
    pend = PendingPlace(cue, "orange", "cup", "t", 380, 274, True, pre, False, 0)
    if case == "reserved":
        ctrl._reserved["slot/orange/0"] = pend
    ctrl._pending_place = pend
    for i in range(4):
        ctrl._resolve_pending_place(i, pre if case == "brief" and i < 2 else post, (7., 3., 1.1), .056)
    assert not ctrl.placed.get("orange") and not ctrl.unconfirmed_commits
    assert ctrl._unstable_slots == ({"slot/orange/0"} if case == "shift" else set())
    if case == "shift":
        assert ctrl._next_slot_and_level("orange")[0] == "slot/orange/1"
        ctrl.placed["orange"] = ["slot/orange/1"]
        assert ctrl._next_slot_and_level("orange")[0] == "slot/orange/2"


@pytest.mark.parametrize("color", ["gray", "black"])
def test_ambiguous_basket_rim_kept_for_rescan_after_tabletop_cup(color):
    ctrl = OnlineRGBController(NS(candidates=lambda _: []))
    slot = f"slot/{color}/0"
    u = 473 if color == "black" else 412
    targets = estimate_tabletop_targets([NS(color=color, mask=_disk_mask(u, 246)),
                                         NS(color="orange", mask=_disk_mask(480, 274))], {})
    b, c = ctrl._associate_tracks(targets, 2680, True)
    assert not ctrl._possible_basket_rim(b)
    ctrl.placed[color] = [slot]
    assert ctrl._possible_basket_rim(b)
    ctrl._record_failure(c)
    ctrl._record_failure(c)
    chosen, _, reason = ctrl._select_next_target(targets)
    assert chosen is c and reason == "defer_possible_basket_rim"
    assert ctrl._select_next_target([b])[0] is b
    assert ctrl.placed[color] == [slot]
    b.u += 45
    assert not ctrl._possible_basket_rim(b)


@pytest.mark.parametrize("case", ["match", "no_cup", "same_rim", "no_rim", "brief", "narrow",
                                   "ambiguous", "disabled", "full", "gray_below", "bright"])
def test_orange_target_black_lift(case):
    cup = NS(color="orange", mask=_disk_mask(396, 274))
    bowl = NS(color="black", mask=_disk_mask(455, 236))
    lower = NS(color="gray" if case == "gray_below" else "black", mask=_disk_mask(455, 252))
    seen = ([] if case == "no_cup" else [cup]) + ([] if case == "no_rim" else [lower])
    if case == "same_rim":
        seen.append(bowl)
    ctrl = OnlineRGBController(NS(candidates=lambda _: seen), verify_grip=case != "disabled", mask_enabled=False)
    targets = estimate_tabletop_targets([cup, bowl], {})
    ctrl.active = targets[0]
    ctrl.last_targets = targets + ([targets[1]] if case == "ambiguous" else [])
    ctrl.active_cue = Cue("Pick the cup.", "c", "c", "slot/orange/0", 0)
    ctrl._locked_slot = "slot/orange/0"
    ctrl._stage_steps = 80
    ctrl.placed["black"] = ["slot/black/0"] * (4 if case == "full" else 1)
    front = np.full((480, 640, 3), 160, np.uint8)
    for i in range(4):
        wrist = front.copy()
        if case != "bright" and (case != "brief" or i >= 2):
            wrist[245:390, 75:245] = 38
        _, text, switched = ctrl.step(1321+i, front, (7., 3., 1.06),
                                      .005 if case == "narrow" else .00673, wrist_rgb=wrist)
    assert switched and not ctrl.placed.get("orange")
    if case in ("match", "gray_below"):
        assert ctrl.active is targets[1] and text == "Stack the bowl."
        assert ctrl.active_cue.slot == "slot/black/0" and ctrl.active_cue.level == 1
        assert ctrl.events[-2]["event"] == "grasp_reassigned"
    elif case == "full":
        assert not text and ctrl.stop_reason == "grasp_destination_unavailable"
    else:
        assert text == "Place the cup." and ctrl.active is targets[0]


@pytest.mark.parametrize("case", ["tilt", "exposed", "committed", "single_scan", "fixed", "last", "offset", "gray"])
def test_visible_upper_rim_defers_lower_bowl_only_with_current_evidence(case):
    top = NS(color="black", mask=_disk_mask(194, 236))
    low = NS(color="gray" if case == "gray" else "black", mask=_disk_mask(193, 256))
    cup = NS(color="orange", mask=_disk_mask(345, 274))
    det = NS(candidates=lambda _: [low] if case == "last" else [low, cup])
    ctrl = OnlineRGBController(det, mode="fixed" if case == "fixed" else "dp", mask_enabled=False)
    for step in ([1437] if case == "single_scan" else [1247, 1437]):
        tracks = ctrl._associate_tracks(estimate_tabletop_targets([top], {}), step, True)
    if case == "committed":
        ctrl.tracks.pop(tracks[0].track_id)
    if case == "offset":
        ctrl.tracks[tracks[0].track_id].u += 30
    rgb = np.full((480, 640, 3), 185, np.uint8)
    if case != "exposed":
        rgb[228:246, 172:216] = 35
    ctrl.step(1667, rgb, (7., 3., 1.1), .056)
    events = [e for e in ctrl.events if e["event"] == "defer_lower_rim"]
    assert bool(events) == (case in ("tilt", "gray"))
    if events:
        assert ctrl.active.color == "orange" and len(ctrl.last_targets) == 2
        assert events[0]["upper"] == tracks[0].track_id
    if case == "last":
        assert ctrl.active.kind == "bowl" and not ctrl.done


@pytest.mark.parametrize("color,v,refresh", [
    ("black", 238, True), ("gray", 253, True), ("black", 270, False),
    ("gray", 284, False), ("orange", 274, False), ("white", 274, False)])
def test_only_tall_bowl_approach_requeries_by_default(color, v, refresh):
    cand = NS(color=color, mask=_disk_mask(193, v))
    ctrl = OnlineRGBController(NS(candidates=lambda _: [cand]), mask_enabled=False)
    rgb = np.full((480, 640, 3), 128, np.uint8)
    ctrl.step(0, rgb, (7., 3., 1.2), .056)
    target, cue = ctrl.active, ctrl.active_cue
    xyz = (target.est_x, target.est_y, L.TABLE_Z + .23)
    ctrl._stage_steps = 29
    assert not ctrl.step(29, rgb, (xyz[0]+.15, *xyz[1:]), .056)[2]
    assert not ctrl.step(30, rgb, xyz, .012)[2]
    switches = [i for i in range(31, 76) if ctrl.step(i, rgb, xyz, .056)[2]]
    assert switches == ([31, 41, 51] if refresh else [])
    assert ctrl.active is target and ctrl.active_cue is cue and len(ctrl.switches) == 1
    assert len([e for e in ctrl.events if e["event"] == "approach_refresh"]) == len(switches)


def _order_target(i, x, kind="cup", level=0):
    return DetectedTarget(str(i), "black" if kind == "bowl" else "orange", kind,
                          _disk_mask(100+i*20, 270), 100+i*20, 270, x, 2.94,
                          .055 * (level+1) if kind == "bowl" else .093, level, str(i))


@pytest.mark.parametrize("start", [0, 1, 2])
def test_dp_basket_travel_matches_exhaustive_routes(start, monkeypatch):
    import itertools
    import math

    ctrl = OnlineRGBController(NS())
    ctrl._last_bin = start
    monkeypatch.setattr(ctrl._dp, "step_cost", lambda *args: 0.)
    ts = [_order_target(i, x, k) for i, (x, k) in enumerate(
        [(6.69, "cup"), (6.87, "bowl"), (7.05, "cup"), (7.27, "bowl")])]
    anchors = ((7., 2.75), (6.71, 2.685), (7.23, 2.705))

    def length(order):
        prev, total = start, 0.
        for t in order:
            total += math.dist(anchors[prev], (t.est_x, t.est_y))
            prev = 1 if t.kind == "bowl" else 2
        return total

    pick = ctrl._select_next_target(ts)[0]
    routes = list(itertools.permutations(ts))
    assert min(length(r) for r in routes if r[0] is pick) == pytest.approx(min(map(length, routes)))


def test_dp_deferred_stack_remains_obstacle_and_cups_progress(monkeypatch):
    ctrl = OnlineRGBController(NS())
    bowl, near, far = _order_target(0, 6.8, "bowl", 3), _order_target(1, 6.91), _order_target(2, 7.21)
    ctrl.tracks["0"] = NS(total_fails=2, consec_fails=2)
    seen = []

    def cost(i, mask, scene):
        seen.append([t.name for j, t in enumerate(scene) if mask & (1 << j)])
        return 0.

    monkeypatch.setattr(ctrl._dp, "step_cost", cost)
    chosen, _, reason = ctrl._select_next_target([bowl, near, far])
    assert chosen is far and reason == "prefer_clear_after_stack_failure"
    assert seen and all("0" in row for row in seen)
    assert ctrl._select_next_target([bowl, near])[0] is near
    ctrl.tracks["2"] = NS(total_fails=1, consec_fails=1)
    assert ctrl._select_next_target([bowl, near, far])[0] is near
    assert ctrl.tracks["0"].consec_fails == 2


def test_dp_greedy_retains_failed_stack_clearance():
    ctrl = OnlineRGBController(NS())
    ctrl.tracks["0"] = NS(total_fails=2, consec_fails=2)
    ts = [_order_target(0, 6.8, "bowl", 2), _order_target(1, 6.91)]
    ts.extend(_order_target(i, 7.0 + i*.02) for i in range(2, 14))
    chosen, branch, reason = ctrl._select_next_target(ts)
    assert branch == "dp_greedy" and reason == "prefer_clear_after_stack_failure"
    assert chosen is not ts[0] and chosen is not ts[1]


@pytest.mark.parametrize("reverse", [False, True])
def test_same_color_tracks_keep_failures_on_nearest_global_match(reverse):
    ctrl = OnlineRGBController(NS())
    a, b = _order_target(0, 6.8), _order_target(1, 6.9)
    a.u, b.u = 200, 240
    ctrl._associate_tracks([a, b], 0, True)
    ctrl._record_failure(b)
    ctrl._record_failure(b)
    left, right = _order_target(2, 6.85), _order_target(3, 6.9)
    left.u, right.u = 222, 241
    current = [right, left] if reverse else [left, right]
    ctrl._associate_tracks(current, 100, True)
    assert (left.track_id, right.track_id) == (a.track_id, b.track_id)
    assert ctrl._select_next_target(current)[0] is left
    assert len(ctrl.tracks) == 2


def test_same_color_ambiguous_detection_cannot_steal_exact_match():
    ctrl = OnlineRGBController(NS())
    a = _order_target(0, 6.8)
    ctrl._associate_tracks([a], 0, True)
    ctrl._record_failure(a)
    other, exact = _order_target(1, 6.85), _order_target(2, 6.8)
    exact.u = a.u
    ctrl._associate_tracks([other, exact], 10, True)
    assert ctrl._fail_count(exact) == 1 and ctrl._fail_count(other) == 0


@pytest.mark.parametrize("color", ["gray", "black"])
@pytest.mark.parametrize("level", [1, 2, 3])
def test_stack_confirmation_distinguishes_lower_rim_from_new_layer(color, level):
    from color16.closed_loop import _slot_projection

    ctrl = OnlineRGBController(NS())
    slot = f"slot/{color}/0"
    u, v = _slot_projection(color, slot, level)
    lu, lv = _slot_projection(color, slot, level-1)
    lower = NS(color=color, mask=_disk_mask(lu, lv, 5))
    upper = NS(color=color, mask=_disk_mask(u, v, 5))
    current = np.full((480, 640, 3), 120 if color == "gray" else 40, np.uint8)
    before = np.full_like(current, 210)
    verify = ctrl._verify_destination_rgb
    for pre in (before, current):
        result, info = verify(current, pre, color, "bowl", slot, level, [lower], False)
        assert result == "uncertain" and not info["cand_hit"]
    assert verify(current, current, color, "bowl", slot, level, [lower, upper], False)[0] == "confirmed"
    assert verify(current, current, color, "bowl", slot, level, [upper], True)[0] == "uncertain"


@pytest.mark.parametrize("tries", [1, 2, 3])
def test_blocked_cup_gets_one_bounded_stack_retry(tries):
    ctrl = OnlineRGBController(NS())
    stack = _order_target(0, 6.74, "bowl", 3)
    near = _order_target(1, 6.85)
    far = _order_target(2, 7.17)
    ctrl.tracks["0"] = NS(total_fails=tries, consec_fails=tries)
    ctrl.tracks["2"] = NS(total_fails=1, consec_fails=1)
    chosen, _, reason = ctrl._select_next_target([stack, near, far])
    if tries == 1:
        assert chosen is stack and reason == "retry_blocker_before_cup"
    else:
        assert chosen is near


def test_unrelated_stack_does_not_force_retry():
    ctrl = OnlineRGBController(NS())
    stack = _order_target(0, 6.74, "bowl", 3)
    far = _order_target(1, 7.17)
    ctrl.tracks["0"] = NS(total_fails=1, consec_fails=1)
    assert ctrl._select_next_target([stack, far])[0] is far


@pytest.mark.parametrize("case", ["match", "missing_source", "wrong_width", "no_upper",
                                  "unchanged", "brief", "no_wrist", "multiple", "disabled", "full"])
def test_orange_gray_lift_requires_three_consistent_views(case):
    cup = NS(color="orange", mask=_disk_mask(395, 274))
    lower = NS(color="gray", mask=_disk_mask(444, 287))
    seen = [lower] if case == "missing_source" else [cup, lower]
    if case == "multiple":
        seen.append(NS(color="gray", mask=_disk_mask(346, 286)))
    ctrl = OnlineRGBController(NS(candidates=lambda _: seen), verify_grip=case != "disabled", mask_enabled=False)
    ctrl.active = estimate_tabletop_targets([cup], {})[0]
    ctrl._locked_slot = "slot/orange/1"
    ctrl.active_cue = Cue("Pick the cup.", "c", "c", ctrl._locked_slot, 0)
    ctrl._stage_steps = 80
    ctrl.placed["gray"] = ["slot/gray/0"] * (4 if case == "full" else 1)
    front = np.full((480, 640, 3), (80, 160, 80), np.uint8)
    ctrl._orange_pick_rgb = front.copy()
    if case != "no_upper":
        ctrl._orange_pick_rgb[266:277, 430:459] = 130
    if case == "unchanged":
        front[:] = ctrl._orange_pick_rgb
    for i in range(4):
        wrist = None if case == "no_wrist" or (case == "brief" and i < 2) else np.full_like(front, 130)
        _, text, switched = ctrl.step(120+i, front, (6.8, 2.95, 1.02),
                                     .005 if case == "wrong_width" else .00765, wrist_rgb=wrist)
    assert switched and not ctrl.placed.get("orange")
    if case == "match":
        assert text == "Stack the bowl." and ctrl.active_cue.slot == "slot/gray/0"
        assert ctrl.active_cue.level == 1 and ctrl.events[-2]["event"] == "grasp_reassigned"
    elif case == "full":
        assert ctrl.stop_reason == "grasp_destination_unavailable" and not text
    else:
        assert text == "Place the cup."


@pytest.mark.parametrize("case", ["match", "cup_missing", "rim_missing", "unchanged", "gray_wrist",
                                   "narrow", "ambiguous", "brief", "disabled", "full"])
def test_white_cup_black_stack_identity(case):
    cup = NS(color="white", mask=_disk_mask(509, 273))
    top = NS(color="black", mask=_disk_mask(453, 238))
    lower = NS(color="black", mask=_disk_mask(453, 254))
    seen = ([] if case == "cup_missing" else [cup]) + ([] if case == "rim_missing" else [lower])
    if case == "unchanged":
        seen.append(top)
    ctrl = OnlineRGBController(NS(candidates=lambda _: seen), verify_grip=case != "disabled", mask_enabled=False)
    ctrl.last_targets = estimate_tabletop_targets([cup, top] + ([top] if case == "ambiguous" else []), {})
    ctrl.active = ctrl.last_targets[0]
    ctrl._locked_slot = "slot/white/3"
    ctrl.active_cue = Cue("Pick the cup.", "w", "w", ctrl._locked_slot, 0)
    ctrl._stage_steps = 120
    ctrl.placed["black"] = ["slot/black/0"] * (4 if case == "full" else 1)
    front = np.full((480, 640, 3), 180, np.uint8)
    for i in range(4):
        wrist = np.full_like(front, 135)
        if case != "gray_wrist" and (case != "brief" or i >= 2):
            wrist[245:390, 395:565] = 95
            wrist[245:390, 395:460] = 28
        _, text, switched = ctrl.step(1529+i, front, (6.74, 2.98, 1.03),
                                      .005 if case == "narrow" else .00752, wrist_rgb=wrist)
    assert switched and not ctrl.placed.get("white")
    if case == "match":
        assert ctrl.active is ctrl.last_targets[1] and text == "Stack the bowl."
        assert ctrl.active_cue.slot == "slot/black/0" and ctrl.active_cue.level == 1
        assert ctrl.events[-2]["event"] == "grasp_reassigned"
    elif case == "full":
        assert ctrl.stop_reason == "grasp_destination_unavailable" and not text
    else:
        assert text == "Place the cup."
