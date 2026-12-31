"""Shared Pure-RGB Dual-View (adv45 Front + Wrist) Dynamic Mask Renderer.

Single source of truth used identically by BOTH offline dataset conversion
(`scripts/build_adv45_dualmask_dataset.py`) and online closed-loop evaluation
(`eval_adv45_joint.py`).

Strict Pure-RGB & Proprioception Contract:
  - Zero simulator ground-truth object poses are ever read.
  - Uses ONLY the pure-RGB front `guide` (`mask`, `point`, `axis`, `choice`, `cue`)
    and 7-DoF Franka joint proprioception `q[:7]` via exact analytical FK.
  - Draws a hollow gapped ring + small center/grasp crosshair on the Wrist RGB so
    the physical bowl/cup rim and gripper fingertips remain 100% unoccluded.
"""

from __future__ import annotations

import math
import cv2
import numpy as np

from color16.layout import L, SLOTS

# Exact adv45 45-degree elevated front camera constants (matching camera.adv45.VIEW)
_CAM_F_FRONT = 640.0 * 55.0 / 38.11
_VIEW45_POS = np.array(
    (7.0, 4.203502884254441, 2.18350288425444), dtype=np.float64
)
_VIEW45_QUAT = np.array(
    (0.0, 0.0, 0.38268343236508984, 0.9238795325112867), dtype=np.float64
)

# Exact wrist camera focal length (matching color16/wrist_rim.py & single_arm_franka_cfg.py)
_CAM_F_WRIST = 640.0 * 24.0 / 38.11

# Exact Franka Panda modified DH constants (matching hybrid.motion.fk & IsaacSim panda_hand)
_BASE_POS = np.array((7.0, 2.4, 0.6), dtype=np.float64)
_BASE_ROT = np.array(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)
_DH_A = np.array((0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088), dtype=np.float64)
_DH_D = np.array((0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0), dtype=np.float64)
_DH_CA = np.array((1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), dtype=np.float64)
_DH_SA = np.array((0.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0), dtype=np.float64)
_MOUNT = np.array(
    (
        (math.sqrt(0.5), math.sqrt(0.5), 0.0),
        (-math.sqrt(0.5), math.sqrt(0.5), 0.0),
        (0.0, 0.0, 1.0),
    ),
    dtype=np.float64,
)

# 24 outward unit normals matching hybrid.vision.NORMAL: (-sin(theta), cos(theta))
_THETA24 = np.arange(24, dtype=np.float64) * (2.0 * np.pi / 24.0)
_NORMAL24 = np.column_stack((-np.sin(_THETA24), np.cos(_THETA24)))

# 96-sample unit circle for smooth hollow rim rendering
_ANG96 = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
_RING96_XY = np.column_stack((np.cos(_ANG96), np.sin(_ANG96)))

# Visual prompt colors (matching color16/overlay.py & render44.py)
INK = (14, 19, 41)
WHITE = (255, 255, 255)
CYAN = (0, 255, 255)
ORANGE = (255, 84, 0)
PINK = (255, 48, 204)

# Static bottom housing cutoff in 480x640 wrist view (keeps finger pads visible, avoids palm clutter)
WRIST_V_MAX = 415.0

# Phase string -> integer ID for train_pi05_optimized.py critical-phase loss weighting
PHASE_TO_ID: dict[str, int] = {
    "approach": 0,
    "align": 1,
    "close": 2,
    "lift": 3,
    "carry": 4,
    "lower": 5,
    "release": 6,
    "retreat": 7,
    "home": 8,
}


TIP_M = 0.1034  # panda_hand to fingertip


def _quat_to_axes(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


_VIEW45_AXES = _quat_to_axes(_VIEW45_QUAT)


def project_45(xyz: np.ndarray) -> np.ndarray:
    """Project 3D env-local point(s) onto adv45 640x480 front image."""
    pts = np.asarray(xyz, dtype=np.float64)
    cam = (pts - _VIEW45_POS) @ _VIEW45_AXES
    if np.any(cam[..., 2] >= 0.0):
        raise ValueError("point behind adv45 camera")
    return np.array((320.0, 240.0)) + cam[..., :2] * np.array((_CAM_F_FRONT, -_CAM_F_FRONT)) / (-cam[..., 2:])


def unproject_45(uv: np.ndarray, z: float) -> np.ndarray:
    """Inverse-project 2D adv45 front pixel(s) onto horizontal plane Z = z."""
    uv_arr = np.atleast_2d(np.asarray(uv, dtype=np.float64))
    ray_cam = np.column_stack(
        ((uv_arr - np.array((320.0, 240.0))) / np.array((_CAM_F_FRONT, -_CAM_F_FRONT)), -np.ones(len(uv_arr)))
    )
    ray = ray_cam @ _VIEW45_AXES.T
    return _VIEW45_POS + ray * ((float(z) - _VIEW45_POS[2]) / ray[:, 2:])


def franka_hand_fk(q7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return exact panda_hand (xyz[3], rot[3,3]) in env frame from 7-DoF joints."""
    q = np.asarray(q7, dtype=np.float64)[:7]
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("invalid 7-DoF joint vector")
    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = _BASE_ROT
    tf[:3, 3] = _BASE_POS
    for j in range(7):
        ct = math.cos(float(q[j]))
        st = math.sin(float(q[j]))
        ca = _DH_CA[j]
        sa = _DH_SA[j]
        a = _DH_A[j]
        d = _DH_D[j]
        mat = np.array(
            (
                (ct, -st, 0.0, a),
                (st * ca, ct * ca, -sa, -sa * d),
                (st * sa, ct * sa, ca, ca * d),
                (0.0, 0.0, 0.0, 1.0),
            ),
            dtype=np.float64,
        )
        tf = tf @ mat
    axis7 = tf[:3, 2]
    hand_xyz = tf[:3, 3] + 0.107 * axis7
    hand_rot = tf[:3, :3] @ _MOUNT
    return hand_xyz, hand_rot


def project_wrist(points_3d: np.ndarray, q7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D env-local point(s) into 640x480 wrist camera from q[:7]."""
    hand_xyz, hand_rot = franka_hand_fk(q7)
    cam = (np.asarray(points_3d, dtype=np.float64) - hand_xyz) @ hand_rot
    z = cam[..., 2]
    scale = _CAM_F_WRIST / np.maximum(z, 0.03)
    u = 320.0 + scale * cam[..., 1]
    v = 240.0 - scale * (cam[..., 0] - 0.04)
    return np.stack((u, v), axis=-1), z


def infer_pick_3d_from_guide(g, *, known_level: int | None = None) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Recover pure-RGB 3D rim center, grasp point, stack level, and radius from guide `g`.

    Works identically in offline dataset rendering (`guides.parquet`) and online rollout
    (`AlignedPrompt` / `OnlineRGBController`) with zero simulator ground truth.
    When `known_level` (pure-RGB stack level 0..3 from the initial scan) is supplied,
    unprojects `g.point` directly to that exact rim plane for sub-centimeter accuracy
    across all stack heights (levels 0..3).
    """
    cup = "cup" in g.cue.text
    radius = 0.033 if cup else 0.057
    p = np.asarray(g.point, dtype=np.float64)
    n_vec = _NORMAL24[int(g.choice) % 24]

    if known_level is not None:
        lvl = 0 if cup else int(np.clip(int(known_level), 0, 3))
        h = (0.097 if cup else 0.054) + lvl * L.BOWL_STACK_STEP
        z_rim = L.TABLE_Z + h
        p_xyz = unproject_45(p, z_rim)[0]
        c_xyz = np.array(
            (p_xyz[0] - radius * n_vec[0], p_xyz[1] - radius * n_vec[1], z_rim),
            dtype=np.float64,
        )
        return c_xyz, p_xyz, lvl, float(radius)

    ax = np.asarray(g.axis, dtype=np.float64)
    offset = (ax[1] - ax[0]) / 1.28

    # Determine exact offset sign from adv45 camera projection of outward normal n_vec
    z_ref = L.TABLE_Z + (0.097 if cup else 0.054)
    p_ref = unproject_45(p, z_ref)[0]
    expected_dir = project_45(
        (p_ref[0] + radius * n_vec[0], p_ref[1] + radius * n_vec[1], z_ref)
    ) - p
    if float(np.dot(offset, expected_dir)) < 0.0:
        offset = -offset
    center_uv = p - offset

    best = None
    for lvl in range(1 if cup else 4):
        h = (0.097 if cup else 0.054) + lvl * L.BOWL_STACK_STEP
        z_rim = L.TABLE_Z + h
        c_xyz = unproject_45(center_uv, z_rim)[0]
        p_xyz = np.array(
            (c_xyz[0] + radius * n_vec[0], c_xyz[1] + radius * n_vec[1], z_rim),
            dtype=np.float64,
        )
        p_proj = project_45(p_xyz)
        err_p = float(np.linalg.norm(p_proj - p))
        if best is None or err_p < best[0]:
            best = (err_p, c_xyz, p_xyz, lvl, radius)
    assert best is not None
    _, c_xyz, p_xyz, lvl, radius = best
    return c_xyz, p_xyz, int(lvl), float(radius)


def destination_3d_from_cue(cue, *, support_offset_px: tuple[int, int] | None = None) -> tuple[np.ndarray, float]:
    """Compute pure-RGB 3D destination rim center and radius for Place / Stack."""
    color = cue.slot.split("/")[1]
    cup = color in ("orange", "white")
    radius = 0.033 if cup else 0.057
    level = int(getattr(cue, "level", 0))
    h = (0.097 if cup else 0.054) + level * L.BOWL_STACK_STEP
    z_rim = L.BASKET_FLOOR_Z + h
    sx, sy = SLOTS[cue.slot]
    c_xyz = np.array((float(sx), float(sy), float(z_rim)), dtype=np.float64)
    if support_offset_px is not None and (support_offset_px[0] != 0 or support_offset_px[1] != 0):
        # Convert pure-RGB support69 2D pixel shift into 3D horizontal shift at z_rim
        uv0 = project_45(c_xyz)
        uv1 = uv0 + np.asarray(support_offset_px, dtype=np.float64)
        c_xyz = unproject_45(uv1, z_rim)[0]
    return c_xyz, float(radius)


def paint_wrist_dynamic_mask(
    wrist_rgb: np.ndarray,
    q7: np.ndarray,
    center_xyz: np.ndarray,
    radius: float,
    grasp_xyz: np.ndarray | None = None,
    *,
    is_place: bool = False,
) -> np.ndarray:
    """Render hollow gapped target rim + crosshair onto 480x640 uint8 Wrist RGB."""
    if wrist_rgb.dtype != np.uint8 or wrist_rgb.shape != (480, 640, 3):
        raise ValueError("wrist_rgb must be (480, 640, 3) uint8")
    out = wrist_rgb.copy()
    ring_3d = np.empty((96, 3), dtype=np.float64)
    ring_3d[:, 0] = center_xyz[0] + radius * _RING96_XY[:, 0]
    ring_3d[:, 1] = center_xyz[1] + radius * _RING96_XY[:, 1]
    ring_3d[:, 2] = center_xyz[2]

    uv, z = project_wrist(ring_3d, q7)
    vis = (
        (z > 0.04)
        & (uv[:, 0] >= -40.0)
        & (uv[:, 0] <= 680.0)
        & (uv[:, 1] >= -40.0)
        & (uv[:, 1] <= WRIST_V_MAX)
    )
    if int(vis.sum()) < 6:
        return out

    col = PINK if is_place else CYAN
    for c_rgb, th in ((INK, 5), (col, 2)):
        for k in range(0, 96, 24):
            idxs = np.arange(k - 7, k + 8) % 96
            valid_seg = idxs[vis[idxs]]
            if len(valid_seg) >= 3:
                pts = np.rint(uv[valid_seg]).astype(np.int32)
                cv2.polylines(out, [pts], False, c_rgb, th, cv2.LINE_AA)

    c_uv, c_z = project_wrist(center_xyz[None], q7)
    if c_z[0] > 0.04 and 0.0 <= c_uv[0, 0] < 640.0 and 0.0 <= c_uv[0, 1] <= WRIST_V_MAX:
        pt = tuple(np.rint(c_uv[0]).astype(int))
        cv2.circle(out, pt, 5, INK, -1, cv2.LINE_AA)
        cv2.circle(out, pt, 3, col, -1, cv2.LINE_AA)

    if grasp_xyz is not None and not is_place:
        g_uv, g_z = project_wrist(grasp_xyz[None], q7)
        if g_z[0] > 0.04 and 0.0 <= g_uv[0, 0] < 640.0 and 0.0 <= g_uv[0, 1] <= WRIST_V_MAX:
            gpt = tuple(np.rint(g_uv[0]).astype(int))
            for r_px, c_rgb in ((7, INK), (5, WHITE), (3, ORANGE)):
                cv2.circle(out, gpt, r_px, c_rgb, -1, cv2.LINE_AA)
    return out


TARGET_DIM = 5  # dx, dy, dz (m), hand turn (rad), valid


def target_relative(q7: np.ndarray, target_xyz: np.ndarray, normal: np.ndarray | None = None) -> np.ndarray:
    """Offset from the fingertips to the planned RGB target, for the policy state input.

    Uses the same pure-RGB 3D point that the wrist mask draws. `normal` is the outward
    rim direction at the grasp; the fingers must straddle the rim along it.
    """
    hand, rot = franka_hand_fk(q7)
    d = np.asarray(target_xyz, dtype=np.float64) - (hand + TIP_M * rot[:, 2])
    turn = 0.0
    if normal is not None:
        delta = math.atan2(normal[1], normal[0]) - math.atan2(rot[1, 1], rot[0, 1])
        turn = (delta + math.pi / 2) % math.pi - math.pi / 2
    return np.array((*d, turn, 1.0), dtype=np.float32)


class DualMaskTracker:
    """Causal per-transfer Wrist Dynamic Mask tracker (100% train/eval parity).

    - On Pick approach/align/close (`g.choice is not None`): caches pure-RGB 3D rim
      from the initial unoccluded frame and renders hollow cyan rim + orange grasp dot.
    - On Pick lifting (`g.choice is None`): leaves wrist clean (object is held in hand).
    - On Place / Stack: projects basket slot (plus optional support69 pixel offset)
      and renders hollow magenta landing ring.
    """

    def __init__(self, *, known_radius: bool = False) -> None:
        self._pick_key: tuple[str, str, int] | None = None
        self._pick_center: np.ndarray | None = None
        self._pick_grasp: np.ndarray | None = None
        self._pick_radius: float = 0.057
        self._held: np.ndarray | None = None  # object centre from the fingertips, hand frame
        self.known_radius = bool(known_radius)

    def reset(self) -> None:
        self._held = None
        self._pick_key = None
        self._pick_center = None
        self._pick_grasp = None

    def target_state(self, q7: np.ndarray, g, *, support_offset_px: tuple[int, int] | None = None) -> np.ndarray:
        """Call after `paint_wrist` on the same frame. All zeros while lifting (no target).

        Pick: fingertips to the grasp point. Place: held object centre to the slot centre.
        """
        if g.cue.text.startswith("Pick"):
            if g.choice is None or self._pick_grasp is None:
                return np.zeros(TARGET_DIM, dtype=np.float32)
            return target_relative(q7, self._pick_grasp, self._pick_grasp - self._pick_center)
        center, _ = destination_3d_from_cue(g.cue, support_offset_px=support_offset_px)
        if self._held is not None:  # move the target by the grip offset, so zero means "over the slot"
            center = center - franka_hand_fk(q7)[1] @ self._held
        return target_relative(q7, center)

    def track(self, q7: np.ndarray, g) -> None:
        """Call on every frame. Remembers how the object sits in the hand until lifting starts."""
        if g.cue.text.startswith("Pick") and g.choice is not None and self._pick_center is not None:
            hand, rot = franka_hand_fk(q7)
            tip = hand + TIP_M * rot[:, 2]
            if self.known_radius:
                # Analytical rim-to-center offset along the finger-opening axis (rot[:, 1]):
                # immune to RGB scan XY error and 15-tick close-window hand drift.
                dot = float(np.dot(rot[:, 1], self._pick_center - tip))
                sign_y = 1.0 if dot >= 0.0 else -1.0
                z_off = -0.024 if self._pick_radius < 0.045 else -0.018
                self._held = np.array([0.0, sign_y * self._pick_radius, z_off], dtype=np.float64)
            else:
                self._held = rot.T @ (self._pick_center - tip)

    def paint_wrist(
        self,
        wrist_rgb: np.ndarray,
        q7: np.ndarray,
        g,
        *,
        known_level: int | None = None,
        support_offset_px: tuple[int, int] | None = None,
        explicit_pick_xyz: tuple[float, float, float] | None = None,
        explicit_grasp_xyz: tuple[float, float, float] | None = None,
    ) -> np.ndarray:
        text = g.cue.text
        key = (g.cue.uid, g.cue.slot, int(getattr(g.cue, "level", 0)))
        if text.startswith("Pick"):
            if g.choice is None:
                # Phase 3 lifting: object moves with fingers, leave wrist clean
                return wrist_rgb
            if self._pick_key != key or self._pick_center is None:
                if explicit_pick_xyz is not None:
                    self._pick_center = np.asarray(explicit_pick_xyz, dtype=np.float64)
                    self._pick_radius = 0.033 if "cup" in text else 0.057
                    self._pick_grasp = (
                        np.asarray(explicit_grasp_xyz, dtype=np.float64)
                        if explicit_grasp_xyz is not None
                        else None
                    )
                else:
                    c_xyz, p_xyz, _, rad = infer_pick_3d_from_guide(g, known_level=known_level)
                    self._pick_center = c_xyz
                    self._pick_grasp = p_xyz
                    self._pick_radius = rad
                self._pick_key = key
            return paint_wrist_dynamic_mask(
                wrist_rgb,
                q7,
                self._pick_center,
                self._pick_radius,
                self._pick_grasp,
                is_place=False,
            )

        # Place / Stack phase
        c_xyz, rad = destination_3d_from_cue(g.cue, support_offset_px=support_offset_px)
        return paint_wrist_dynamic_mask(
            wrist_rgb,
            q7,
            c_xyz,
            rad,
            None,
            is_place=True,
        )
