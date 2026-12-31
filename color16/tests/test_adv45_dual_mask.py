"""CPU unit tests for shared adv45 Front+Wrist Pure-RGB Dynamic Mask."""

from __future__ import annotations

import os
from types import SimpleNamespace
import numpy as np

os.environ.setdefault("COLOR16_BASKETS", "farther")

from color16 import adv45_dual_mask as dm
from color16.layout import L, SLOTS


def test_view45_roundtrip_and_fk_sanity():
    pts = np.array(
        [
            [6.95, 3.00, L.TABLE_Z + 0.054],
            [7.15, 2.92, L.TABLE_Z + 0.097],
            [6.70, 2.685, L.BASKET_FLOOR_Z + 0.088],
        ],
        dtype=float,
    )
    uv = dm.project_45(pts)
    for i in range(len(pts)):
        rec = dm.unproject_45(uv[i], pts[i, 2])[0]
        assert np.allclose(rec, pts[i], atol=1e-9)

    q_home = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])
    xyz, rot = dm.franka_hand_fk(q_home)
    assert xyz.shape == (3,) and rot.shape == (3, 3)
    assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-12)
    assert abs(np.linalg.det(rot) - 1.0) < 1e-12
    # At HOME, panda_hand sits above table near robot base x=7.0
    assert abs(xyz[0] - 7.0) < 0.05 and xyz[2] > 1.0


def test_infer_pick_3d_recovers_all_stack_levels():
    """Synthetic pure-RGB guide round-trip recovers exact level 0..3 & <1mm center."""
    for kind, radius, levels in (("cup", 0.033, (0,)), ("bowl", 0.057, (0, 1, 2, 3))):
        for lvl in levels:
            h = (0.097 if kind == "cup" else 0.054) + lvl * L.BOWL_STACK_STEP
            c_true = np.array([6.96, 3.02, L.TABLE_Z + h], dtype=float)
            choice = 6
            n_vec = dm._NORMAL24[choice]
            p_true = np.array([c_true[0] + radius * n_vec[0], c_true[1] + radius * n_vec[1], c_true[2]])

            c_uv = dm.project_45(c_true)
            p_uv = dm.project_45(p_true)
            offset = p_uv - c_uv
            axis = np.stack([p_uv - 0.64 * offset, p_uv + 0.64 * offset])

            # Build synthetic mask spanning rim top to table foot
            foot_uv = dm.project_45([c_true[0], c_true[1] + (0.031 if kind == "cup" else 0.038), L.TABLE_Z])
            mask = np.zeros((480, 640), dtype=bool)
            y0 = max(0, int(round(c_uv[1] - 18)))
            y1 = min(479, int(round(foot_uv[1])))
            x0 = max(0, int(round(c_uv[0] - 25)))
            x1 = min(639, int(round(c_uv[0] + 25)))
            mask[y0 : y1 + 1, x0 : x1 + 1] = True

            g = SimpleNamespace(
                cue=SimpleNamespace(text=f"Pick the {kind}.", uid="u0", slot="slot/gray/0", level=0),
                choice=choice,
                point=tuple(p_uv.tolist()),
                axis=tuple(map(tuple, axis.tolist())),
                mask=mask,
            )
            c_est, p_est, lvl_est, rad_est = dm.infer_pick_3d_from_guide(g)
            assert lvl_est == lvl, f"{kind} lvl={lvl} got {lvl_est}"
            assert abs(rad_est - radius) < 1e-9
            assert np.linalg.norm(c_est - c_true) < 0.002
            assert np.linalg.norm(p_est - p_true) < 0.002


def test_dual_mask_tracker_pick_lift_place_lifecycle():
    """Verify Pick draws cyan+orange, Phase 3 lift leaves wrist untouched, Place draws pink."""
    q_over = np.array([0.0, -0.35, 0.0, -2.05, 0.0, 1.70, 0.785])
    hand_xyz, hand_rot = dm.franka_hand_fk(q_over)
    # Place a synthetic target 22 cm directly in front of wrist camera (+hand_z)
    c_xyz = hand_xyz + 0.22 * hand_rot[:, 2]
    p_xyz = c_xyz + np.array([0.057, 0.0, 0.0])

    wrist = np.full((480, 640, 3), 120, dtype=np.uint8)
    tracker = dm.DualMaskTracker()

    # 1. Pick approach -> wrist gets cyan/orange overlay
    g_pick = SimpleNamespace(
        cue=SimpleNamespace(text="Pick the bowl.", uid="gray-t00", slot="slot/gray/0", level=0),
        choice=0,
    )
    w_pick = tracker.paint_wrist(
        wrist, q_over, g_pick, explicit_pick_xyz=tuple(c_xyz), explicit_grasp_xyz=tuple(p_xyz)
    )
    assert not np.array_equal(w_pick, wrist)
    # Confirm orange grasp dot pixels exist
    assert ((w_pick[:, :, 0] > 240) & (w_pick[:, :, 1] < 100) & (w_pick[:, :, 2] < 20)).any()

    # 2. Pick phase 3 (lifting, choice=None) -> wrist untouched
    g_lift = SimpleNamespace(
        cue=SimpleNamespace(text="Pick the bowl.", uid="gray-t00", slot="slot/gray/0", level=0),
        choice=None,
    )
    w_lift = tracker.paint_wrist(wrist, q_over, g_lift)
    assert np.array_equal(w_lift, wrist)

    # 3. Place / Stack -> magenta pixels when slot is in view
    slot_xy = SLOTS["slot/gray/0"]
    c_place = np.array([slot_xy[0], slot_xy[1], L.BASKET_FLOOR_Z + 0.054])
    w_place = dm.paint_wrist_dynamic_mask(wrist, q_over, c_xyz, 0.057, None, is_place=True)
    assert ((w_place[:, :, 0] > 240) & (w_place[:, :, 1] < 80) & (w_place[:, :, 2] > 180)).any()
    # Destination helper with offset shifts 3D position cleanly
    c0, _ = dm.destination_3d_from_cue(SimpleNamespace(slot="slot/gray/0", level=1))
    c1, _ = dm.destination_3d_from_cue(SimpleNamespace(slot="slot/gray/0", level=1), support_offset_px=(4, -2))
    assert abs(c0[2] - c1[2]) < 1e-12 and np.linalg.norm(c1[:2] - c0[:2]) > 0.002


Q = np.array([0.1, 0.35, 0.05, -1.95, 0.02, 2.3, 0.9])


def test_target_relative_is_zero_at_the_grasp_and_measures_turn():
    hand, rot = dm.franka_hand_fk(Q)
    tip = hand + dm.TIP_M * rot[:, 2]
    fingers = rot[:, 1]
    out = dm.target_relative(Q, tip, fingers)
    assert out.shape == (dm.TARGET_DIM,) and np.allclose(out, [0, 0, 0, 0, 1], atol=1e-6)
    # the two fingers are interchangeable
    assert np.allclose(dm.target_relative(Q, tip, -fingers)[3], 0, atol=1e-6)
    a = np.arctan2(fingers[1], fingers[0]) + 0.5
    turned = dm.target_relative(Q, tip + [0.03, -0.02, 0.01], np.array([np.cos(a), np.sin(a), 0]))
    assert np.allclose(turned, [0.03, -0.02, 0.01, 0.5, 1], atol=1e-6)


def test_target_state_follows_the_drawn_target():
    image = np.zeros((480, 640, 3), np.uint8)
    cue = SimpleNamespace(text="Pick the cup.", uid="a", slot="slot/white/0", level=0)
    g = SimpleNamespace(cue=cue, choice=6, point=dm.project_45(np.array([7.1, 2.95, L.TABLE_Z + 0.097])), axis=None)
    t = dm.DualMaskTracker()
    assert np.array_equal(t.target_state(Q, g), np.zeros(5))  # nothing drawn yet
    t.paint_wrist(image, Q, g, known_level=0)
    hand, rot = dm.franka_hand_fk(Q)
    assert np.allclose(t.target_state(Q, g)[:3], np.array([7.1, 2.95, L.TABLE_Z + 0.097]) - hand - dm.TIP_M * rot[:, 2], atol=1e-6)
    assert np.array_equal(t.target_state(Q, SimpleNamespace(cue=cue, choice=None)), np.zeros(5))  # lifting
    place = SimpleNamespace(cue=SimpleNamespace(text="Place the cup.", uid="a", slot="slot/white/0", level=0), choice=None)
    got = t.target_state(Q, place)
    assert got[3] == 0 and got[4] == 1 and np.allclose(got[:3] + hand + dm.TIP_M * rot[:, 2], dm.destination_3d_from_cue(place.cue)[0], atol=1e-6)


def test_place_target_is_zero_when_the_held_object_is_over_the_slot():
    image = np.zeros((480, 640, 3), np.uint8)
    hand, rot = dm.franka_hand_fk(Q)
    tip = hand + dm.TIP_M * rot[:, 2]
    pick = SimpleNamespace(text="Pick the bowl.", uid="a", slot="slot/gray/0", level=0)
    g = SimpleNamespace(cue=pick, choice=3, point=dm.project_45(np.array([7.1, 2.95, L.TABLE_Z + 0.054])), axis=None)
    t = dm.DualMaskTracker()
    t.track(Q, g)  # before anything is drawn: ignored
    assert t._held is None
    t.paint_wrist(image, Q, g, known_level=0)
    t.track(Q, g)
    held = t._pick_center - tip
    t.track(Q + 0.1, SimpleNamespace(cue=pick, choice=None))  # lifting keeps the last value
    place = SimpleNamespace(cue=SimpleNamespace(text="Place the bowl.", uid="a", slot="slot/gray/0", level=0), choice=None)
    slot = dm.destination_3d_from_cue(place.cue)[0]
    assert np.allclose(t.target_state(Q, place)[:3], slot - (tip + held), atol=1e-6)
    # the offset turns with the hand
    q2 = Q.copy()
    q2[6] += 0.7
    hand2, rot2 = dm.franka_hand_fk(q2)
    centre = hand2 + dm.TIP_M * rot2[:, 2] + rot2 @ rot.T @ held
    assert np.allclose(t.target_state(q2, place)[:3], slot - centre, atol=1e-6)
    t.reset()
    assert t._held is None
