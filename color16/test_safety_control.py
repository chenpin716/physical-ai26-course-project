"""CPU unit tests for Architecture Plan A: Clearance-Aware DP, Semantic Pick Verification,
Pure-RGB Kinematic Safety Filter, and Receding-Horizon Temporal Ensembling.
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from color16.closed_loop import (
    OnlinePickTracker,
    OnlineRGBController,
    SwitchConfig,
    project_point,
)
from color16.layout import L
from color16.safety_control import (
    KinematicSafetyFilter,
    Obstacle,
    SafetyConfig,
    TemporalEnsembleBuffer,
    build_pure_rgb_obstacles,
)


def _disk_mask(u, v, r=10):
    yy, xx = np.ogrid[:480, :640]
    return (xx - u) ** 2 + (yy - v) ** 2 <= r * r


def test_clearance_aware_dp_peels_dense_cluster_outside_in():
    # Three tightly spaced cups at x = 6.905, 7.000, 7.095 (0.095 m spacing).
    # The middle cup is sandwiched on BOTH left and right; DP must pick an outer cup first!
    coords = [(6.905, 2.95), (7.000, 2.95), (7.095, 2.95)]
    masks = [_disk_mask(*project_point(x, y, L.TABLE_Z + 0.075), 9) for x, y in coords]

    class ThreeCupRowDetector:
        def candidates(self, rgb):
            return [NS(color="orange", mask=m) for m in masks]

    ctrl = OnlineRGBController(ThreeCupRowDetector(), mode="dp", mask_enabled=True, travel_weight=0.0)
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
    ctrl.step(0, rgb, (7.0, 2.75, 0.95), 0.06)
    assert ctrl.active is not None
    # Must NOT pick the sandwiched middle cup (est_x ~ 7.000)!
    assert abs(ctrl.active.est_x - 7.000) > 0.05


def test_semantic_pick_verification_never_aborts_stacked_bowls():
    u_b, v_b = project_point(6.95, 2.94, L.TABLE_Z + 0.043)
    mask_b = _disk_mask(u_b, v_b, 12)

    class BowlDetector:
        def candidates(self, rgb):
            return [NS(color="gray", mask=mask_b)]

    # Even if enable_semantic_wrong_grasp=True, stacked bowls MUST NEVER abort when another bowl sits underneath!
    cfg = SwitchConfig(
        confirm_frames=2,
        min_pick_steps=2,
        min_place_steps=2,
        max_pick_steps=50,
        enable_semantic_wrong_grasp=True,
    )
    ctrl = OnlineRGBController(
        BowlDetector(), mode="dp", mask_enabled=True, switch_cfg=cfg, visibility_cls=OnlinePickTracker
    )
    rgb_stack = np.full((480, 640, 3), 120, dtype=np.uint8)
    rgb_stack[mask_b] = (140, 140, 140)
    ctrl.step(0, rgb_stack, (7.0, 2.75, 0.95), 0.06)
    for s in range(1, 6):
        ctrl.step(s, rgb_stack, (6.95, 2.94, L.TABLE_Z + 0.31), 0.006)
    assert ctrl.held is True
    assert ctrl.wrong_grasp_recoveries == 0
    assert ctrl.active_cue.text == "Place the bowl."


def test_semantic_pick_verification_opt_in_catches_wrong_cup_grasp():
    u_c, v_c = project_point(6.95, 2.94, L.TABLE_Z + 0.075)
    mask_c = _disk_mask(u_c, v_c, 10)

    class CupDetector:
        def candidates(self, rgb):
            return [NS(color="orange", mask=mask_c)]

    cfg = SwitchConfig(
        confirm_frames=2,
        min_pick_steps=2,
        min_place_steps=2,
        max_pick_steps=50,
        enable_semantic_wrong_grasp=True,
    )
    ctrl = OnlineRGBController(
        CupDetector(), mode="dp", mask_enabled=True, switch_cfg=cfg, visibility_cls=OnlinePickTracker
    )
    rgb_with_cup = np.full((480, 640, 3), 120, dtype=np.uint8)
    rgb_with_cup[mask_c] = (230, 110, 30)

    ctrl.step(0, rgb_with_cup, (7.0, 2.75, 0.95), 0.06)
    for s in range(1, 10):
        ctrl.step(s, rgb_with_cup, (7.10, 2.94, L.TABLE_Z + 0.31), 0.006)
        assert not ctrl.held
    assert ctrl.wrong_grasp_recoveries >= 1


def test_early_low_altitude_empty_grasp_recovery():
    u_c, v_c = project_point(6.90, 2.90, L.TABLE_Z + 0.075)

    class OneCupDetector:
        def candidates(self, rgb):
            return [NS(color="white", mask=_disk_mask(u_c, v_c, 9))]

    cfg = SwitchConfig(confirm_frames=2, min_pick_steps=5, max_pick_steps=170, low_empty_confirm_frames=12)
    ctrl = OnlineRGBController(OneCupDetector(), mode="dp", switch_cfg=cfg)
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
    ctrl.step(0, rgb, (7.0, 2.75, 0.95), 0.06)

    # Fingers pinched completely shut on empty air (0.0005 m) at LOW altitude -> must recover well before step 170!
    for s in range(1, 60):
        ctrl.step(s, rgb, (6.90, 2.86, L.TABLE_Z + 0.14), 0.0005)
        if ctrl.recoveries > 0:
            break
    assert ctrl.recoveries == 1
    assert s < 55


def test_kinematic_safety_filter_lifts_loaded_transit_and_transparent_on_empty_pick():
    sf = KinematicSafetyFilter(SafetyConfig())
    # Simple diagonal-like Jacobian: joint 0 -> +X, joint 1 -> +Y, joint 2 -> +Z
    J = np.zeros((3, 7), dtype=np.float64)
    J[0, 0] = 0.5
    J[1, 1] = 0.5
    J[2, 2] = 0.5
    q_curr = np.zeros(7, dtype=np.float64)
    action_low = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

    obs = [Obstacle(x=7.00, y=2.92, radius=0.050, top_z=L.TABLE_Z + 0.095, tag="orange_0")]
    goal_far = (7.25, 2.95)
    ee_low = (7.00, 2.92, L.TABLE_Z + 0.16)

    # 1. Empty pick approach -> 100% transparent (never fights close-range descent)
    safe_empty, inter_empty, _ = sf.filter_action(ee_low, J, q_curr, action_low, obs, goal_far, is_holding=False)
    assert inter_empty is False
    assert np.allclose(safe_empty, action_low)

    # 2. Loaded transit low over non-active obstacle -> must intervene and lift Z (joint 2 > 0), keeping gripper!
    safe_act, intervened, viol = sf.filter_action(ee_low, J, q_curr, action_low, obs, goal_far, is_holding=True)
    assert intervened is True
    assert viol > 0.04
    assert safe_act[2] > 0.01  # lifted along J_z
    assert safe_act[0] == pytest.approx(0.0, abs=1e-6)  # horizontal untouched
    assert safe_act[7] == pytest.approx(-1.0)  # gripper untouched

    # 3. High above obstacle -> zero intervention
    ee_high = (7.00, 2.92, L.TABLE_Z + 0.32)
    safe_hi, inter_hi, _ = sf.filter_action(ee_high, J, q_curr, action_low, obs, goal_far, is_holding=True)
    assert inter_hi is False
    assert np.allclose(safe_hi, action_low)

    # 4. Inside active goal access cone -> 100% transparent pass-through even while holding!
    goal_near = (7.02, 2.93)
    safe_in, inter_in, _ = sf.filter_action(ee_low, J, q_curr, action_low, obs, goal_near, is_holding=True)
    assert inter_in is False
    assert np.allclose(safe_in, action_low)


def test_build_pure_rgb_obstacles_excludes_active_target_and_includes_placed():
    t1 = NS(uid="black_0", kind="bowl", est_x=6.95, est_y=2.95, est_height=0.165)
    t2 = NS(uid="orange_0", kind="cup", est_x=7.15, est_y=2.95, est_height=0.093)
    obs = build_pure_rgb_obstacles([t1, t2], active_uid="black_0", placed={"white": ["slot/white/0"]})
    tags = {o.tag for o in obs}
    assert "black_0" not in tags
    assert "orange_0" in tags
    assert "placed_slot/white/0" in tags


def test_temporal_ensemble_buffer_blends_arm_and_keeps_latest_gripper():
    buf = TemporalEnsembleBuffer(query_stride=4, decay=0.1)
    calls = {"n": 0}

    def predict():
        calls["n"] += 1
        if calls["n"] == 1:
            # Chunk 1: arm=0.0, gripper=+1.0
            c = np.zeros((10, 8), dtype=np.float32)
            c[:, 7] = 1.0
            return c
        # Chunk 2 (at step 4): arm=1.0, gripper=-1.0
        c = np.ones((10, 8), dtype=np.float32)
        c[:, 7] = -1.0
        return c

    # Steps 0..3: only chunk 1 active -> arm=0.0, grip=+1.0
    for _ in range(4):
        a = buf.step(predict)
        assert np.allclose(a[:7], 0.0)
        assert a[7] == pytest.approx(1.0)
    assert calls["n"] == 1

    # Step 4: chunk 2 queried -> arm smoothly blended between 0.0 and 1.0 (favoring newer chunk 2 > 0.5),
    # gripper crisply takes latest chunk (-1.0), NOT averaged to 0!
    a4 = buf.step(predict)
    assert calls["n"] == 2
    assert 0.52 < float(a4[0]) < 0.70
    assert a4[7] == pytest.approx(-1.0)

    # Reset clears history
    buf.reset()
    a_reset = buf.step(predict)
    assert calls["n"] == 3
    assert np.allclose(a_reset[:7], 1.0)


@pytest.mark.parametrize("kind", ["cup", "bowl"])
@pytest.mark.parametrize("case", ["correct", "aligned", "tilted", "closed", "closing", "far", "high",
                                  "singular", "limit", "self_correct", "unknown_side"])
def test_rim_servo_residual(kind, case):
    from color16.safety_control import RimServo
    u, v = project_point(7., 2.92, L.TABLE_Z + .062)
    target = NS(uid="t", kind=kind, est_x=7., est_y=2.92, u=u, v=v, est_level=2)
    radius = .033 if kind == "cup" else .057
    offset = {"far": .24, "aligned": radius, "unknown_side": .005}.get(case, radius+.026)
    height = .173 if kind == "cup" else .137 + 2*L.BOWL_STACK_STEP
    xyz = (7., 2.92+offset, L.TABLE_Z + height + (.22 if case == "high" else .04))
    quat = [1., 0., 0., 0.] if case == "tilted" else [0., 1., 0., 0.]
    jac = np.eye(6, 7)
    if case == "singular":
        jac[:] = 0.
    cmd = np.zeros(8, dtype=np.float32)
    cmd[7] = -1. if case == "closing" else 1.
    if case == "self_correct":
        cmd[1] = -.025
    limits = np.tile([-1., 1.], (7, 1))
    if case == "limit":
        limits[1, 0] = -.001
    original = cmd.copy()
    result, event = RimServo().correct(target, xyz, quat, jac, np.zeros(7), cmd,
                                      .006 if case == "closed" else .056, limits)
    np.testing.assert_array_equal(original, cmd)
    if case == "correct":
        assert 0 < event["correction_mm"] <= 6 and -.00601 <= result[1] < 0
        np.testing.assert_array_equal(result[2:], cmd[2:])
    else:
        assert event is None
        np.testing.assert_array_equal(result, cmd)


@pytest.mark.parametrize("color,level", [("white", 0), ("black", 3)])
@pytest.mark.parametrize("case", ["fast", "slow", "retreat", "released", "protected", "limit",
                                  "gap", "newcue", "far", "high", "braking", "singular"])
def test_release_damping(color, level, case):
    from color16.safety_control import ReleaseDamper, SLOTS

    cue = NS(slot=f"slot/{color}/0", level=level)
    height = .173 if color == "white" else .137 + level * L.BOWL_STACK_STEP
    xyz = np.array([*SLOTS[cue.slot], L.BASKET_FLOOR_Z + height + .012])
    jac = np.eye(6, 7)
    q = np.zeros(7)
    command = np.zeros(8, dtype=np.float32)
    command[2] = .018 if case == "braking" else -.018
    command[7] = 1.
    original = command.copy()
    limits = np.tile([-1., 1.], (7, 1))
    if case == "limit":
        limits[2, 1] = -.017
    if case == "singular":
        jac[:] = 0
    if case == "far":
        xyz[0] += .15
    if case == "high":
        xyz[2] += .05
    delta = {"slow": .002, "retreat": -.012}.get(case, .012)
    damper = ReleaseDamper()
    assert damper.update(0, cue, xyz + [0, 0, delta], .006, jac, q, command, limits)[1] is None
    if case == "newcue":
        cue = NS(**vars(cue))
    out, info = damper.update(2 if case == "gap" else 1, cue, xyz,
                              .05 if case == "released" else .006, jac, q, command, limits,
                              protected=case == "protected")
    np.testing.assert_array_equal(command, original)
    if case == "fast":
        assert info["correction_mm"] == 4.
        original[2] += .004
    np.testing.assert_allclose(out, original, atol=2e-6)
