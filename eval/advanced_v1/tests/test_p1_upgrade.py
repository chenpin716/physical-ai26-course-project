"""CPU unit tests for Priority 1 upgrades: RTC, Risk-Aware DP, HELM Verifier, and Cadence."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from color16.layout import SLOTS
from connected.network import prepare
from eval_adv45_joint import JointActorAdv45
from helm_verifier import (
    BowlColorMemory,
    can_clean_drop_on_timeout,
    post_release_basket_check,
    verify_bowl_colors,
)
from network_r3 import NetworkR3, crowded_slots
from rtc_r3 import GuidedRTCProcessor


def _make_target(uid, color, kind, x, y, level=0, lean=None):
    mask = np.zeros((480, 640), dtype=bool)
    cv2.circle(mask.view(np.uint8), (320, 240), 25, 1, -1)
    est_h = 0.09 if kind == "cup" else 0.054 + int(level) * 0.032
    return SimpleNamespace(
        uid=uid,
        color=color,
        kind=kind,
        est_x=float(x),
        est_y=float(y),
        est_z=0.7092,
        est_height=float(est_h),
        est_level=int(level),
        lean=lean,
        tick=0,
        profile="eval153",
        pixel_count=int(mask.sum()),
        confidence=0.95,
        pickable=True,
        mask=mask,
        bbox=(295, 215, 345, 265),
    )


def test_rtc_true_vjp_propagates_to_future_steps_and_spares_gripper():
    proc = GuidedRTCProcessor(execution_horizon=6, max_guidance_weight=5.0, schedule="exp", guide_dims=7)
    torch.manual_seed(0)
    x_t = torch.randn(1, 12, 10)
    prev = torch.ones(1, 8, 8) * 2.0

    # Coupling matrix across time: step t+1 depends on step t, so VJP must backprop
    # prefix error (steps 0..5) into future steps (>= 6) when x_t has grad enabled!
    def coupled_denoiser(x):
        out = 0.5 * x.clone()
        out[:, :-1, :7] = out[:, :-1, :7] + 0.35 * x[:, 1:, :7]
        out[:, :, 7] = 0.4 * x[:, :, 7] + 0.2 * x[:, :, 0]
        return out

    raw = coupled_denoiser(x_t)
    guided = proc.denoise_step(
        x_t=x_t,
        prev_chunk_left_over=prev,
        inference_delay=0,
        time=0.5,
        original_denoise_step_partial=coupled_denoiser,
        execution_horizon=6,
    )
    assert torch.isfinite(guided).all()
    # Future step 6 has prefix weight 0, yet receives non-zero VJP guidance via time coupling!
    assert float((guided[:, 6, :7] - raw[:, 6, :7]).abs().max()) > 1e-3
    # Gripper dim 7 and padding dims 8..9 must remain strictly unperturbed
    assert torch.allclose(guided[:, :, 7:], raw[:, :, 7:], atol=1e-6)
    # None prev_chunk returns exact raw denoiser output
    same = proc.denoise_step(x_t, None, 0, 0.5, coupled_denoiser, 6)
    assert torch.allclose(same, raw)


def test_rtc_pulls_prefix_toward_previous_chunk_under_flow_integration():
    proc = GuidedRTCProcessor(execution_horizon=6, max_guidance_weight=5.0, schedule="exp", guide_dims=7)
    target_val = torch.full((1, 10, 8), 1.5)
    # Constant-velocity denoiser toward 0 (so unguided flow lands near 0)
    def to_zero(x):
        return x

    torch.manual_seed(42)
    x_unguided = torch.randn(1, 10, 8)
    x_guided = x_unguided.clone()
    n_steps = 10
    dt = -1.0 / n_steps
    for s in range(n_steps):
        t = 1.0 + s * dt
        x_unguided = x_unguided + dt * to_zero(x_unguided)
        v_g = proc.denoise_step(x_guided, target_val, 2, t, to_zero, 6)
        x_guided = x_guided + dt * v_g

    err_unguided = float((x_unguided[:, :2, :7] - 1.5).abs().mean())
    err_guided = float((x_guided[:, :2, :7] - 1.5).abs().mean())
    assert err_guided < 0.25 * err_unguided
    assert torch.allclose(x_guided[:, :, 7], x_unguided[:, :, 7], atol=1e-6)


def test_risk_dp_tall_stack_crossing_and_adjacent_cup_spacing():
    # Cup on the green-basket side behind a 4-layer bowl stack along carry segment to red basket
    # World coords: green basket ~(6.71, 2.685), red basket ~(7.18, 2.685), table center ~(6.95, 2.95)
    tall_bowl = _make_target("b_tall", "black", "bowl", 7.05, 2.86, level=3)
    cup = _make_target("c_behind", "orange", "cup", 6.88, 3.04, level=0)
    start = np.array([6.80, 3.05])
    targets = [tall_bowl, cup]
    ep = prepare(targets, {}, {})

    # With risk_dp=True, DP clears tall_bowl first so carrying cup doesn't cross it
    net_risk = NetworkR3(ep, targets, start, risk_dp=True)
    sol_risk = net_risk.solve()
    tr = sol_risk.trace()
    assert tr["path"][0]["uid"] == "b_tall"

    # Two orange cups with all 4 slots free: _spread_cup_cols + align() must agree with zero mismatch
    from connected.plan import align
    from network_r3 import _spread_cup_cols

    c1 = _make_target("c1", "orange", "cup", 6.95, 2.95, level=0)
    c2 = _make_target("c2", "orange", "cup", 7.06, 2.97, level=0)
    ep_cups = prepare([c1, c2], {}, {})
    free = tuple(ep_cups.cup_columns["orange"])
    chosen = _spread_cup_cols(free, (), 2, "orange")
    ep_cups.cup_columns["orange"] = chosen + tuple(c for c in free if c not in chosen)
    columns = dict(ep_cups.cup_columns)
    net_cups = NetworkR3(ep_cups, [c1, c2], np.array([6.95, 2.90]), risk_dp=True)
    tr_cups = net_cups.solve().trace()
    # Must pass align() without raising Reobserve("unexpected slot assignment")!
    align(ep_cups, columns, tr_cups)
    s_idx = sorted(int(p["slot"].rsplit("/", 1)[1]) for p in tr_cups["path"])
    assert s_idx[1] - s_idx[0] >= 2

    # Direct crowded_slots check for adjacent_cost
    keys = ("slot/orange/0", "slot/orange/1", "slot/orange/2", "slot/orange/3")
    consumed = (True, True, True, True)
    # Only slot 0 is filled -> bitmask 0b1110 = 14
    crowd = crowded_slots(keys, consumed, np.array([14], dtype=np.int32), set(), adjacent_cost=0.08)
    assert crowd[0, 1] == pytest.approx(0.08)
    assert crowd[0, 2] == pytest.approx(0.0)
    assert crowd[0, 3] == pytest.approx(0.0)


def test_helm_verify_bowl_colors_on_real_eval_frames():
    runs = Path("/mnt/nvme2/work/physical-ai-v2/runs")
    cases = [
        (
            runs / "v1-grip-mix-016000-multi20-b1-hover48-grasp32-std/trial-14/observations/11-start.png",
            _make_target("v2280_0", "black", "bowl", 6.9831, 2.9322, level=3),
            "gray",
        ),
        (
            runs / "v1-grip-mix-016000-fresh20-b1-hover48-grasp32-avoid/trial-08/observations/06-start.png",
            _make_target("mem1273_0", "black", "bowl", 6.957, 2.968, level=0),
            "gray",
        ),
        (
            runs / "v1-grip-mix-016000-fresh20-b1-hover48-grasp32-avoid/trial-14/observations/07-start.png",
            # Brightest true black bowl across all 40 tables must stay black
            _make_target("c1329_2", "black", "bowl", 6.890, 2.960, level=2),
            "black",
        ),
        (
            runs / "v1-grip-mix-016000-multi20-b1-hover48-grasp32-std/trial-14/observations/11-start.png",
            # Empty bare tabletop spot must stay black (table_rb_drop ~ 0)
            _make_target("empty_table", "black", "bowl", 6.80, 3.12, level=0),
            "black",
        ),
    ]
    for img_path, target, expected in cases:
        if not img_path.exists():
            pytest.skip(f"missing reference image {img_path}")
        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[:, :640]
        updated, flips = verify_bowl_colors(rgb, [target])
        assert updated[0].color == expected, f"failed on {target.uid}: flips={flips}"
        assert len(flips) == (1 if expected == "gray" else 0)


def test_bowl_color_memory_retry_and_removal_underneath():
    runs = Path("/mnt/nvme2/work/physical-ai-v2/runs")
    p7 = runs / "v1-grip-mix-016000-fresh20-p1core/trial-08/observations/07-start.png"
    p8 = runs / "v1-grip-mix-016000-fresh20-p1core/trial-08/observations/08-start.png"
    if not (p7.exists() and p8.exists()):
        pytest.skip("missing fresh20-p1core trial-08 reference frames")
    rgb7 = cv2.cvtColor(cv2.imread(str(p7)), cv2.COLOR_BGR2RGB)[:, :640]
    rgb8 = cv2.cvtColor(cv2.imread(str(p8)), cv2.COLOR_BGR2RGB)[:, :640]

    # 1) Even without memory, strong p75 rule catches fresh20 t08 #07 (med=115, p75=175)
    t7 = _make_target("c1385_0", "black", "bowl", 6.950, 2.979, level=0)
    upd7, fl7 = verify_bowl_colors(rgb7, [t7])
    assert upd7[0].color == "gray" and fl7[0]["source"] == "rgb"

    # 2) With memory: retry on dark/shadowed frame preserves gray, and clear_removed lets lower black stay black!
    cm = BowlColorMemory()
    cm.record(6.949, 2.993)
    dark = np.full((480, 640, 3), 40, dtype=np.uint8)
    upd_retry, fl_retry = verify_bowl_colors(dark, [t7], color_memory=cm)
    assert upd_retry[0].color == "gray" and fl_retry[0]["source"] == "retry_memory"

    # Once gray top bowl is removed, clear_removed clears that column so lower black bowl (#08) stays black!
    cm.clear_removed(6.950, 2.979)
    t8 = _make_target("c1753_0", "black", "bowl", 6.957, 2.980, level=1)
    upd8, fl8 = verify_bowl_colors(rgb8, [t8], color_memory=cm)
    assert upd8[0].color == "black" and fl8 == []


def test_helm_timeout_clean_drop_and_post_release_check():
    # Compute a real FK pose over slot/white/0 via IK-free direct check using HOME vs moved pose
    from color16 import adv45_dual_mask as dm

    q_home = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.0, 0.0])
    hand, rot = dm.franka_hand_fk(q_home[:7])
    tip = hand + dm.TIP_M * rot[:, 2]
    # Over its own XY with low enough z -> True (HOME tip z is ~1.18, > 0.92 so False!)
    assert can_clean_drop_on_timeout(q_home, (float(tip[0]), float(tip[1]))) is False
    assert can_clean_drop_on_timeout(q_home, (float(tip[0]), float(tip[1])), max_tip_z_m=1.30) is True
    assert can_clean_drop_on_timeout(q_home, (float(tip[0]) + 0.25, float(tip[1])), max_tip_z_m=1.30) is False

    # Post-release visual change check
    blank = np.full((720, 1280, 3), 120, dtype=np.uint8)
    same = post_release_basket_check(blank, blank.copy(), "slot/orange/0", 0)
    assert same["observed_change"] is False
    changed = blank.copy()
    changed[:] = 200
    diff = post_release_basket_check(blank, changed, "slot/orange/0", 0)
    assert diff["observed_change"] is True
    assert diff["changed_frac"] == 1.0


def test_actor_cadence_place_hover_and_release_horizon():
    # Lightweight unit test without loading weights
    actor = JointActorAdv45.__new__(JointActorAdv45)
    actor.pick_horizon = 16
    actor.place_horizon = 12
    actor.near_horizon = 4
    actor.hover_horizon = 48
    actor.grasp_horizon = 32
    actor.place_hover_horizon = 12
    actor.release_horizon = 12
    actor.rtc_enabled = True
    actor.uses_target = False
    actor.grip = -1
    actor.command = "Place the cup."
    actor._chunk = np.zeros((48, 8), dtype=np.float64)
    actor._raw_chunk = torch.zeros((1, 50, 8))
    actor._chunk_idx = 12
    actor.last_front_vis = None
    actor.last_wrist_vis = None
    actor.stats = dict(n_infer=0, t_infer_s=0.0, t_render_s=0.0)

    infer_calls = []

    def fake_infer(fv, wv, q, cmd, *extra):
        infer_calls.append(cmd)
        chunk = np.zeros((48, 8), dtype=np.float64)
        chunk[:, 7] = -1.0  # keep holding cup
        return chunk

    actor._infer_chunk = fake_infer
    actor.prompt = SimpleNamespace(
        ready=True,
        step_causal=lambda tick, front, q, grip: (
            SimpleNamespace(cue=SimpleNamespace(text="Place the cup.")),
            "carry",
        ),
        render_dual=lambda front, wrist, q, guide, mode: (guide, front, wrist),
    )

    q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.0, 0.0])
    img = np.zeros((16, 16, 3), dtype=np.uint8)

    # Hovering during Place uses place_hover_horizon=12 (NOT 48!), so chunk_idx=12 triggers replan
    actor.act(1, img, img, q, hovering=True, near_contact=False)
    assert len(infer_calls) == 1
    assert actor._chunk_idx == 1

    # Near contact during Place uses release_horizon=12 (NOT 4!), so chunk_idx=4 does NOT truncate
    actor._chunk_idx = 4
    actor.act(2, img, img, q, hovering=False, near_contact=True)
    assert len(infer_calls) == 1
    assert actor._chunk_idx == 5

    # Reaching chunk_idx=12 triggers replan
    actor._chunk_idx = 12
    actor.act(3, img, img, q, hovering=False, near_contact=True)
    assert len(infer_calls) == 2

    # Clearing chunk resets _raw_chunk too
    actor._clear_chunk()
    assert actor._raw_chunk is None
    assert actor._chunk is None
