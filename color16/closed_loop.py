"""Pure-RGB + proprioception closed-loop DP + SADP + Target-Mask controller for Color16.

Zero simulator ground-truth poses are ever read or passed to the policy:
- Tabletop object discovery & tracking: pure-RGB `LightingRims` + `PickVisibility`.
- Task ordering: online `BitmaskDPPlanner.step_cost()` over currently visible tabletop objects
  (prioritizing tall bowl stacks first, then unoccluded cups, then floor bowls).
- Destination cues: exact shared `destination(cue, approach=True)` and `stack_waypoint`
  geometry + `color16.overlay.overlay` (100% train/eval parity).
- Phase switching (Pick -> Place/Stack -> Next Pick + drop recovery): pure proprioception
  (7-DoF Franka FK end-effector pose + 2-finger gripper opening) + RGB disappearance check.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Iterable

import numpy as np

from color16.controller import Cue, KINDS, cup_slot_columns, overlay
from color16.layout import BINS, L, SLOTS
from color16.overlay import slot_mask
from scripts.sadp.dp_planner import BitmaskDPPlanner, SceneObject


# Camera constants matching V/placement.py (OpenGL orientation w,x,y,z and lens).
_CAM_Q = np.array((0.00747, 0.00888, 0.64418, 0.76479), dtype=float)
_CAM_Q = _CAM_Q / np.linalg.norm(_CAM_Q)
_CAM_F = 640.0 * 55.0 / 38.11


def project_point(x: float, y: float, z: float) -> tuple[float, float]:
    """Fixed front-camera projection (identical to V/placement.py:project)."""
    point = np.array((x, y, z), dtype=float) - np.asarray(L.FRONT_POSITION, dtype=float)
    axis = -_CAM_Q[1:]
    u = 2.0 * np.cross(axis, point)
    cx, cy, cz = point + _CAM_Q[0] * u + np.cross(axis, u)
    if not np.isfinite((cx, cy, cz)).all() or cz >= 0:
        raise ValueError("invalid projection")
    return (320.0 + _CAM_F * cx / -cz, 240.0 - _CAM_F * cy / -cz)


def unproject_to_z(u: float, v: float, z: float) -> tuple[float, float]:
    """Exact analytical inverse of `project_point` onto horizontal world plane Z=z."""
    d_cam = np.array(((u - 320.0) / _CAM_F, -(v - 240.0) / _CAM_F, -1.0), dtype=float)
    # Inverse rotation of -_CAM_Q[1:] is +_CAM_Q[1:].
    axis = _CAM_Q[1:]
    t_cross = 2.0 * np.cross(axis, d_cam)
    d_world = d_cam + _CAM_Q[0] * t_cross + np.cross(axis, t_cross)
    if abs(d_world[2]) < 1e-8:
        raise ValueError("ray parallel to horizontal plane")
    cam_pos = np.asarray(L.FRONT_POSITION, dtype=float)
    lam = (z - cam_pos[2]) / d_world[2]
    if lam <= 0:
        raise ValueError("plane behind camera")
    hit = cam_pos + lam * d_world
    return float(hit[0]), float(hit[1])


def destination_mask(cue: Cue, *, approach: bool = True) -> np.ndarray:
    """Exact train/eval parity destination waypoint mask (Place or Stack)."""
    colour = cue.slot.split("/")[1]
    if cue.text == "Stack the bowl.":
        height = L.BASKET_FLOOR_Z + 0.10 + cue.level * L.BOWL_STACK_STEP
    else:
        heights = {"white": 0.145, "orange": 0.10, "gray": 0.10, "black": 0.10}
        height = L.BASKET_FLOOR_Z + (heights[colour] if approach else 0.0)
    xy = project_point(*SLOTS[cue.slot], height)
    return slot_mask((480, 640), xy, 5)


@dataclass
class DetectedTarget:
    uid: str
    color: str
    kind: str
    mask: np.ndarray
    u: float
    v: float
    est_x: float
    est_y: float
    est_height: float
    est_level: int = 0
    track_id: str = ""


@dataclass
class TrackedItem:
    """Persistent cross-frame tabletop object identity for pure-RGB SceneMemory."""

    track_id: str
    color: str
    kind: str
    u: float
    v: float
    est_x: float
    est_y: float
    est_height: float
    est_level: int
    last_seen_step: int
    seen_frames: int = 1
    consec_fails: int = 0
    total_fails: int = 0
    occluded: bool = False
    missing_clean_scans: int = 0


@dataclass
class PendingPlace:
    """Deferred placement confirmation waiting for an unoccluded destination view."""

    cue: Cue
    color: str
    kind: str
    track_id: str
    source_u: float
    source_v: float
    released_cleanly: bool
    pre_rgb: np.ndarray | None
    pre_had_cand: bool
    created_step: int
    checks: int = 0
    neighbor_slot: str = ""
    neighbor_frames: int = 0


def make_robust_detector():
    """Return calibrated pure-RGB LightingRims with tapered-bowl upper-wall fallback.

    Fixes rare ray-tracing threshold flicker where an unoccluded tabletop gray bowl scores
    0.46-0.499 (just under 0.50) and tapers inward on rows 5-9 of `supported_patch`.
    Zero simulator GT is ever read.
    """
    import cv2
    from check_multi_rim import calibrated
    from dense_rims import LightingRims

    class RobustLightingRims(LightingRims):
        def weak_rim_check(self, image, hsv):
            original = super().weak_rim_check(image, hsv)

            def verify(kind, x, y, score):
                if original(kind, x, y, score):
                    return True
                if kind == "cup":
                    # Far-edge white cups against the bright wall can lose contrast on one side.
                    if score < 0.49 or y < 255:
                        return False
                    patch = image[y + 5 : y + 31, x - 25 : x + 26]
                    if patch.shape[:2] != (26, 51):
                        return False
                    edges = cv2.absdiff(patch[:, 2:], patch[:, :-2]).max(axis=2)
                    side_scores = [(side.max(axis=1) > 20).mean() for side in (edges[:, :13], edges[:, -13:])]
                    _, sat, val = cv2.split(hsv[y : y + 30, x - 10 : x + 11])
                    return bool(
                        val.shape[0] == 30
                        and max(side_scores) >= 0.85
                        and float(((sat < 38) & (val > 175)).mean()) >= 0.96
                    )
                if kind != "bowl" or score < 0.46 or y > 298:
                    return False
                width, tol, height, half = 29, 8, 5, 17
                patch = image[y : y + height, x - width - tol - 1 : x + width + tol + 2]
                if patch.shape[:2] != (height, 2 * (width + tol) + 3):
                    return False
                diff = cv2.absdiff(patch[:, 2:], patch[:, :-2])
                edges = diff.mean(axis=2)
                span = 2 * tol + 1
                side_scores = [(side.max(axis=1) > 18).mean() for side in (edges[:, :span], edges[:, -span:])]
                if min(side_scores) < 0.60 or max(side_scores) < 0.80:
                    return False
                _, sat, val = cv2.split(hsv[y : y + 10, x - half : x + half + 1])
                if val.shape[0] < 10 or float(val.std()) < 4.0:
                    return False
                v_med = float(np.median(val))
                black_ok = v_med < 95 and ((sat < 115) & (val < 135)).mean() >= 0.90
                gray_ok = v_med >= 105 and ((sat < 75) & (val > 90) & (val < 215)).mean() >= 0.90
                return bool(black_ok or gray_ok)

            return verify

    return calibrated(RobustLightingRims)


def _mask_centroid(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean())


def _is_already_placed(color: str, u: float, v: float, placed: dict[str, list[str]]) -> bool:
    """Reject detections coinciding with already-confirmed placements in baskets."""
    kind = KINDS[color]
    if kind == "bowl":
        n = len(placed.get(color, ()))
        if n <= 0:
            return False
        # Color16 has at most 4 bowls per color; once all 4 are delivered, ignore any tumbled bowls
        # resting anywhere inside green_basket so the controller never re-picks from the basket.
        if n >= 4 and 365.0 <= u <= 530.0 and 200.0 <= v <= 270.0:
            return True
        sx, sy = SLOTS[f"slot/{color}/0"]
        for lvl in range(n):
            pu, pv = project_point(sx, sy, L.BASKET_FLOOR_Z + 0.043 + lvl * L.BOWL_STACK_STEP)
            if abs(u - pu) <= 18.0 and abs(v - pv) <= 11.0:
                return True
        return False
    # Cups in red_basket (LightingRims cup mask centroid sits around z = BASKET_FLOOR_Z + 0.075 m)
    for slot_name in placed.get(color, ()):
        if slot_name not in SLOTS:
            continue
        sx, sy = SLOTS[slot_name]
        pu, pv = project_point(sx, sy, L.BASKET_FLOOR_Z + 0.075)
        if abs(u - pu) <= 18.0 and abs(v - pv) <= 18.0:
            return True
    return False


def estimate_tabletop_targets(
    candidates: Iterable,
    placed: dict[str, list[str]],
    *,
    counter_start: int = 0,
) -> list[DetectedTarget]:
    """Convert pure-RGB `Candidate(color, mask)` list into tabletop DP objects."""
    targets: list[DetectedTarget] = []
    for k, cand in enumerate(candidates):
        if cand.color not in KINDS or not np.any(cand.mask):
            continue
        u, v = _mask_centroid(cand.mask)
        if _is_already_placed(cand.color, u, v, placed):
            continue
        kind = KINDS[cand.color]
        if kind == "cup":
            # LightingRims cup mask is rim-weighted (z ~ TABLE_Z + 0.075 m); unprojecting at 0.075 m
            # gives <5 mm Y accuracy (red_basket front row is at y=2.773, tabletop cups at y>=2.86).
            ex, ey = unproject_to_z(u, v, L.TABLE_Z + 0.075)
            if ey < 2.815:
                continue
            est_level = 0
            est_h = 0.093
        else:
            # Infer stack height level from pixel row v (tabletop level-0 bowls sit around v=275-298;
            # each extra stacked bowl lifts the rim ~14-16 px upward). Already-placed green_basket bowls
            # are filtered above via exact `_is_already_placed(color, u, v, placed)`!
            est_level = max(0, min(3, int(round((284.0 - v) / 15.5))))
            ex, ey = unproject_to_z(u, v, L.TABLE_Z + 0.043 + est_level * L.BOWL_STACK_STEP)
            est_h = 0.055 + 0.055 * est_level
        targets.append(
            DetectedTarget(
                uid=f"{cand.color}_det{counter_start + k}",
                color=cand.color,
                kind=kind,
                mask=cand.mask.copy(),
                u=u,
                v=v,
                est_x=ex,
                est_y=ey,
                est_height=est_h,
                est_level=est_level,
            )
        )
    return targets


@dataclass
class SwitchConfig:
    """Pure proprioception + RGB SADP phase-switching thresholds (zero GT).

    Calibrated from real Franka `panda_hand` traces on `verify-floor-brake-full-seed43`:
    - Pick->Place (ph4): hand_z - TABLE_Z in [0.301, 0.319] m, finger_sum in [0.0045, 0.0078] m.
    - Place->NextPick (ph7 end): hand_z - TABLE_Z in [0.290, 0.369] m, finger_sum = 0.056 m.
    """

    # Gripper total opening f0 + f1 (meters). Open ~0.056-0.080 m, rim grasp ~0.004-0.009 m, empty ~0.000 m.
    grip_closed_max_m: float = 0.025
    grip_empty_min_m: float = 0.0020
    grip_open_min_m: float = 0.045
    pick_lift_z_m: float = L.TABLE_Z + 0.285
    place_retreat_z_m: float = L.TABLE_Z + 0.275
    confirm_frames: int = 4
    min_pick_steps: int = 40
    min_place_steps: int = 35
    max_pick_steps: int = 170
    max_place_steps: int = 260
    clear_view_z_m: float = L.TABLE_Z + 0.24
    pending_place_wait_frames: int = 4
    max_holding_timeouts: int = 2
    enable_semantic_wrong_grasp: bool = False
    low_empty_max_m: float = 0.0012
    low_empty_confirm_frames: int = 24


class OnlinePickTracker:
    """Pure-RGB online visibility tracker without an arbitrary 55-frame cutoff.

    Keeps the target mask illuminated whenever the stationary object is confirmed in the current
    frame (either via patch consistency OR fresh LightingRims overlap >= 0.50), and cleanly
    drops the mask (`None`) the instant the gripper occludes or lifts the object.
    """

    def __init__(self, detector, color: str, start_rgb: np.ndarray, anchor_mask: np.ndarray) -> None:
        self.detector = detector
        self.color = color
        self.anchor = anchor_mask.astype(bool).copy()
        self.ref_rgb = start_rgb.copy()
        self._confirm_patch = None
        try:
            from temporal import confirm_patch

            self._confirm_patch = confirm_patch
        except ImportError:
            self._confirm_patch = None

    def is_still_present(self, rgb: np.ndarray) -> bool:
        """Pure-RGB semantic verification: True if the target still sits untouched at its anchor patch."""
        if self._confirm_patch is not None:
            return self._confirm_patch(self.ref_rgb, rgb, self.anchor, min_keep=0.80) is not None
        if not np.any(self.anchor):
            return False
        diff = np.abs(rgb[self.anchor].astype(np.float32) - self.ref_rgb[self.anchor].astype(np.float32)).mean()
        return bool(diff < 10.0)

    def current(self, rgb: np.ndarray, elapsed: int) -> np.ndarray | None:
        if self._confirm_patch is not None:
            vis = self._confirm_patch(self.ref_rgb, rgb, self.anchor, min_keep=0.80)
            if vis is not None:
                return vis
        matches = []
        anchor_area = int(self.anchor.sum())
        for obj in self.detector.candidates(rgb):
            if obj.color != self.color:
                continue
            overlap = int(np.count_nonzero(obj.mask & self.anchor))
            if overlap >= 0.45 * max(int(obj.mask.sum()), anchor_area):
                matches.append(obj.mask)
        if len(matches) == 1:
            return matches[0]
        return None


def _slot_projection(color: str, slot: str, level: int) -> tuple[float, float]:
    sx, sy = SLOTS[slot]
    if KINDS[color] == "cup":
        z = L.BASKET_FLOOR_Z + 0.075
    else:
        z = L.BASKET_FLOOR_Z + 0.043 + max(0, int(level)) * L.BOWL_STACK_STEP
    return project_point(sx, sy, z)


def _roi_bounds(u: float, v: float, half_w: int = 18, half_h: int = 16, h: int = 480, w: int = 640) -> tuple[int, int, int, int]:
    y0 = max(0, int(round(v)) - half_h)
    y1 = min(h, int(round(v)) + half_h + 1)
    x0 = max(0, int(round(u)) - half_w)
    x1 = min(w, int(round(u)) + half_w + 1)
    return y0, y1, x0, x1


def _roi_color_fraction(rgb_roi: np.ndarray, color: str) -> float:
    """Pure-RGB color pixel fraction inside a destination ROI (zero GT)."""
    if rgb_roi.size == 0:
        return 0.0
    arr = rgb_roi.astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    vmax = np.maximum(np.maximum(r, g), b)
    vmin = np.minimum(np.minimum(r, g), b)
    chroma = vmax - vmin
    if color == "black":
        mask = (vmax < 75.0) & (chroma < 45.0)
    elif color == "gray":
        mask = (vmax >= 65.0) & (vmax <= 185.0) & (chroma < 32.0)
    elif color == "orange":
        mask = (r > 135.0) & ((r - b) > 55.0) & (r > g + 15.0)
    elif color == "white":
        mask = (vmin > 175.0) & (chroma < 35.0)
    else:
        return 0.0
    return float(mask.mean())


def _candidate_matches_slot(cands: Iterable, color: str, pu: float, pv: float, kind: str, *,
                            layer_gap: float | None = None) -> bool:
    dy_tol = 22.0 if kind == "cup" else 16.0
    dx_tol = 28.0
    for cand in cands:
        if getattr(cand, "color", None) != color or not np.any(cand.mask):
            continue
        cu, cv = _mask_centroid(cand.mask)
        if layer_gap is not None and abs(cv - pv) >= layer_gap / 2:
            continue
        if abs(cu - pu) <= dx_tol and abs(cv - pv) <= dy_tol:
            return True
    return False


def _is_destination_occluded_by_tabletop(
    pu: float,
    pv: float,
    tabletop_targets: Iterable[DetectedTarget],
) -> bool:
    """True if a visible foreground tabletop object overlaps the basket slot projection in front RGB."""
    for t in tabletop_targets:
        if t.kind == "bowl":
            if abs(t.u - pu) <= 38.0 and (t.v - 34.0) <= pv <= (t.v + 24.0):
                return True
        else:
            if abs(t.u - pu) <= 24.0 and (t.v - 22.0) <= pv <= (t.v + 24.0):
                return True
    return False


class OnlineRGBController:
    """Closed-loop DP + SADP + Pure-RGB Target-Mask controller for one Color16 lane.

    Enforces:
    - P0-A: Separate `confirmed`, `timeout`, `dropped`, `uncertain` place outcomes; only
      visually verified placements commit to `placed`; never emits bogus `"Pick the bowl."`
      when no target is active.
    - P0-B: Shared canonical `cup_slot_columns` with demonstration `Episode`, online
      multi-frame cup count estimation (zero GT), locked slot across Pick->Place, and
      overflow protection (max 4 cup slots / 4 bowl stack levels).
    - P1: Recover-before-reselect (zero ghost switches), cross-frame `SceneMemory` with
      bowl-layer separation & consecutive failure deferral, and structured per-event logs.
    """

    def __init__(
        self,
        detector,
        *,
        mode: str = "dp",
        mask_enabled: bool = True,
        outer_white_first: bool = True,
        space_white_pair: bool = False,
        white_rightward: bool = True,
        full_row_outward: bool = False,
        orange_row_outward: bool = True,
        travel_weight: float = 0.22,
        switch_cfg: SwitchConfig | None = None,
        visibility_cls=None,
        first_pass: bool = False,
        stack_clearance: bool = False,
        risk_dp: bool = False,
        lift_check: bool = False,
        tilted_rim: bool = False,
        continuous: bool = False,
        verify_grip: bool = False,
    ) -> None:
        if mode not in ("dp", "fixed"):
            raise ValueError(f"unsupported planner mode {mode!r}")
        self.detector = detector
        self.mode = mode
        self.mask_enabled = mask_enabled
        self.outer_white_first = outer_white_first
        self.space_white_pair = space_white_pair
        self.white_rightward = white_rightward
        self.full_row_outward = full_row_outward
        self.orange_row_outward = orange_row_outward
        self.travel_weight = travel_weight
        self.cfg = switch_cfg or SwitchConfig()
        self._visibility_cls = visibility_cls
        self.first_pass = first_pass
        self.stack_clearance = stack_clearance
        self.risk_dp = risk_dp
        self.lift_check = lift_check
        self.tilted_rim = tilted_rim
        self.continuous = continuous
        self.verify_grip = verify_grip
        self._dp = BitmaskDPPlanner(fail_penalty=10.0)
        self.reset()

    def reset(self) -> None:
        self.placed: dict[str, list[str]] = {}
        self.held: bool = False
        self.revision: int = 0
        self.active: DetectedTarget | None = None
        self._orange_pick_rgb = None
        self._arrival = None
        self._closing_started = False
        self.active_cue: Cue | None = None
        self.last_targets: list[DetectedTarget] = []
        self._tracker = None
        self._stage_steps: int = 0
        self._pick_confirm: int = 0
        self._grip_votes = 0
        self._lift_identity = None
        self._lift_uv = None
        self._place_confirm: int = 0
        self._empty_confirm: int = 0
        self._low_empty_confirm: int = 0
        self._wrong_grasp_confirm: int = 0
        self._det_counter: int = 0
        self._track_counter: int = 0
        self._last_bin: int = 0  # 0=start, 1=green, 2=red
        self._done: bool = False
        self.stop_reason = ""
        self._pick_rescan_z = None
        self._pick_grace = 0
        self._reserved: dict[str, PendingPlace] = {}
        self._failed_sites = []
        self._settling = {}
        self._unstable_slots = set()
        self._refresh_at = None
        self._refreshes = 0
        self._prior_neighbors = 0
        self._retry_site = False
        self._gray_sites = []
        self._known_cups = {"orange": 0, "white": 0}
        self._empty_scans: int = 0
        self.switches: list[dict] = []
        self.recoveries: int = 0
        self.wrong_grasp_recoveries: int = 0

        # P0-A explicit state & place verification
        self.action_mode: str = "noop"  # "policy" | "noop" | "recover_empty" | "recover_holding"
        self.cache_reset_reason: str = ""
        self.last_place_outcome: str = ""
        self.unconfirmed_commits: int = 0
        self.place_outcomes: dict[str, int] = {
            "confirmed": 0,
            "confirmed_occluded": 0,
            "timeout_holding": 0,
            "timeout_failed": 0,
            "dropped": 0,
            "uncertain": 0,
            "unconfirmed_failed": 0,
        }
        self._pending_place: PendingPlace | None = None
        self._place_pre_rgb: np.ndarray | None = None
        self._place_pre_had_cand: bool = False
        self._opened_over_basket_frames: int = 0
        self._holding_timeouts: int = 0
        self._placed_missing_streak: dict[str, int] = {}

        # P0-B online unknown-count cup estimation & locked slot
        self._est_cup_total: dict[str, int] = {"white": 0, "orange": 0}
        self._cup_inc_streak: dict[str, tuple[int, int]] = {"white": (0, 0), "orange": (0, 0)}
        self._locked_slot: str | None = None
        self._locked_level: int = 0

        # P1 SceneMemory & structured event log
        self.tracks: dict[str, TrackedItem] = {}
        self.events: list[dict] = []
        self.last_event: dict | None = None
        self._last_selection_branch: str = ""
        self._last_selection_reason: str = ""
        self._last_n_candidates: int = 0
        self._last_mask_valid: bool = False

    def _emit_event(
        self,
        step: int,
        event: str,
        *,
        ee_z: float = 0.0,
        finger_opening_m: float = 0.0,
        track_id: str = "",
        text: str = "",
        slot: str = "",
        level: int = -1,
        n_candidates: int | None = None,
        selection_branch: str = "",
        selection_reason: str = "",
        mask_valid: bool = False,
        cache_reset_reason: str = "",
        recovery_reason: str = "",
        place_outcome: str = "",
        committed: bool = False,
    ) -> None:
        rec = dict(
            step=int(step),
            event=event,
            track_id=track_id,
            text=text,
            slot=slot,
            level=int(level),
            n_candidates=int(self._last_n_candidates if n_candidates is None else n_candidates),
            selection_branch=selection_branch or self._last_selection_branch,
            selection_reason=selection_reason or self._last_selection_reason,
            finger_opening_m=round(float(finger_opening_m), 5),
            ee_z=round(float(ee_z), 4),
            mask_valid=bool(mask_valid),
            cache_reset_reason=cache_reset_reason,
            recovery_reason=recovery_reason,
            place_outcome=place_outcome,
            committed=bool(committed),
            action_mode=self.action_mode,
        )
        self.events.append(rec)
        self.last_event = rec

    def notify_recovery_complete(self) -> None:
        """Called by rollout harness after executing `recover_empty` or `recover_holding`."""
        if self.action_mode == "recover_holding" and self.active_cue is not None:
            self.action_mode = "policy"
        else:
            self.action_mode = "noop"
        self.cache_reset_reason = ""

    def _record_failure(self, target: DetectedTarget | None) -> None:
        if target is None:
            return
        trk = self.tracks.get(target.track_id)
        if trk is not None:
            trk.consec_fails += 1
            trk.total_fails += 1

    def _site_failures(self, target, candidates):
        # Match by RGB position and stack level, even after tracker IDs churn.
        # Removing a nearby obstruction creates a new approach opportunity.
        neighbors = self._neighbors(target, candidates)
        return sum(color == target.color and level == target.est_level
                   and math.hypot(u - target.u, v - target.v) <= 10
                   and neighbors >= prior
                   for color, level, u, v, prior in self._failed_sites)

    @staticmethod
    def _neighbors(target, candidates):
        return sum(t is not target and math.hypot(t.est_x - target.est_x, t.est_y - target.est_y) < .135
                   for t in candidates)

    def _arrival_near_pick(self, front, xyz, opening):
        """Replan on repeated new obstacles only while high and still empty."""
        if opening < self.cfg.grip_open_min_m:
            self._closing_started = True
        if self._closing_started or xyz[2] < self.cfg.clear_view_z_m:
            self._arrival = None
            return False
        if self._stage_steps == 0 or self._stage_steps % 4:
            return False
        nearby = []
        for t in estimate_tabletop_targets(self.detector.candidates(front), self.placed):
            if any(t.kind == p.kind and math.hypot(t.u-p.u, t.v-p.v) <= 12
                   for p in self.last_targets):
                continue
            gap = math.hypot(t.est_x-self.active.est_x, t.est_y-self.active.est_y)
            if gap < .135:
                nearby.append((gap, t.color, t.u, t.v))
        if not nearby:
            self._arrival = None
            return False
        _, color, u, v = min(nearby)
        prior = self._arrival
        stable = prior and prior[0] == color and math.hypot(u-prior[1], v-prior[2]) <= 8
        self._arrival = (color, u, v, prior[3]+1 if stable else 1)
        return self._arrival[3] >= 3

    def _refresh_approach(self, step, xyz, opening):
        # Re-query with current wrist RGB and proprioception only before closure.
        if self.held or not self.active or opening < self.cfg.grip_open_min_m:
            return
        t = self.active
        if math.hypot(xyz[0] - t.est_x, xyz[1] - t.est_y) > .09:
            return
        if xyz[2] > L.TABLE_Z + .25 + t.est_level * L.BOWL_STACK_STEP:
            return
        if self._stage_steps < 10 or self._refreshes >= 3:
            return
        if self._refresh_at is not None and step - self._refresh_at < (7 if self._retry_site else 10):
            return
        if self._stage_steps % 50 == 0 and self._refresh_at is None:
            return
        self._refresh_at = step
        self._refreshes += 1
        self.revision += 1
        self.cache_reset_reason = "approach_refresh"
        self._emit_event(step, "approach_refresh", track_id=t.track_id, ee_z=xyz[2],
                         finger_opening_m=opening, mask_valid=self._last_mask_valid,
                         cache_reset_reason=self.cache_reset_reason)

    def _fail_count(self, target: DetectedTarget) -> int:
        trk = self.tracks.get(target.track_id)
        return int(trk.total_fails) if trk is not None else 0

    def _consec_fail_count(self, target: DetectedTarget) -> int:
        trk = self.tracks.get(target.track_id)
        return int(trk.consec_fails) if trk is not None else 0

    @property
    def done(self) -> bool:
        return self._done

    def active_goal_xy(self) -> tuple[float, float] | None:
        """Current pure-RGB goal XY (active tabletop target during Pick, destination slot during Place/Stack)."""
        if self.active is None or self.active_cue is None:
            return None
        if not self.held:
            return (self.active.est_x, self.active.est_y)
        return SLOTS.get(self.active_cue.slot)

    def _update_online_cup_counts(self, targets: list[DetectedTarget]) -> None:
        """Estimate total per-color cup count online from confirmed + held + visible tabletop cups."""
        for color in ("white", "orange"):
            n_placed = len(self.placed.get(color, []))
            n_held = 1 if (self.held and self.active is not None and self.active.color == color) else 0
            n_vis = sum(1 for t in targets if t.color == color)
            cand_total = min(4, n_placed + n_held + n_vis)
            cur = self._est_cup_total[color]
            if cur == 0 and cand_total > 0:
                # Initial observation sets baseline estimate immediately.
                self._est_cup_total[color] = cand_total
                self._cup_inc_streak[color] = (cand_total, 1)
            elif cand_total > cur:
                prev_val, prev_len = self._cup_inc_streak[color]
                new_len = (prev_len + 1) if cand_total == prev_val else 1
                self._cup_inc_streak[color] = (cand_total, new_len)
                # Require 2 consecutive scans before increasing estimate (rejects 1-frame FP spikes).
                if new_len >= 2:
                    self._est_cup_total[color] = min(4, cand_total)
            else:
                self._cup_inc_streak[color] = (cur, 0)

    def prime_inventory(self, before, after):
        """Lower bound from two settled front images, independent of the task manifest."""
        def observed(rgb):
            targets = estimate_tabletop_targets(list(self.detector.candidates(rgb)), self.placed, counter_start=0)
            return {c: min(4, sum(t.color == c for t in targets)) for c in self._known_cups}

        first, counts = observed(before), observed(after)
        for color in counts:
            self._known_cups[color] = self._est_cup_total[color] = min(first[color], counts[color])

    def _next_slot_and_level(self, color: str) -> tuple[str | None, int]:
        """Compute canonical next unused destination slot and stack level (returns (None, -1) if full)."""
        used = self.placed.get(color, []) + [k for k, v in self._reserved.items() if v.color == color]
        used += [k for k in self._settling.keys() | self._unstable_slots if k.split("/")[1] == color]
        if KINDS[color] == "bowl" and f"slot/{color}/0" in self._reserved:
            return None, -1
        if len(used) >= 4:
            return None, -1
        if KINDS[color] == "bowl":
            return f"slot/{color}/0", len(used)
        est_n = max(len(used) + 1, self._est_cup_total.get(color, 0))
        cols = cup_slot_columns(
            color,
            est_n,
            outer_white_first=self.outer_white_first,
            space_white_pair=self.space_white_pair,
            white_rightward=self.white_rightward,
            full_row_outward=self.full_row_outward,
            orange_row_outward=self.orange_row_outward,
        )
        used_set = set(used)
        for col in cols:
            slot = f"slot/{color}/{col}"
            if slot not in used_set:
                return slot, 0
        # Fallback if a previously confirmed slot wasn't in the shorter prefix: pick any unused slot in full 4-slot order.
        full_cols = cup_slot_columns(
            color,
            4,
            outer_white_first=self.outer_white_first,
            space_white_pair=self.space_white_pair,
            white_rightward=self.white_rightward,
            full_row_outward=self.full_row_outward,
            orange_row_outward=self.orange_row_outward,
        )
        for col in full_cols:
            slot = f"slot/{color}/{col}"
            if slot not in used_set:
                return slot, 0
        return None, -1

    def _match_tracks(self, targets):
        """Maximize valid matches, then minimize total RGB displacement per color/layer."""
        groups = {}
        for i, t in enumerate(targets):
            groups.setdefault((t.color, t.kind, t.est_level), []).append(i)
        matches = {}
        for key, indices in groups.items():
            indices.sort(key=lambda i: (targets[i].u, targets[i].v))
            # Mask over current detections, not the potentially longer occlusion history.
            plans = {0: (0., ())}
            for tid, trk in self.tracks.items():
                if (trk.color, trk.kind, trk.est_level) != key:
                    continue
                previous = tuple(plans.items())
                for j, i in enumerate(indices):
                    d = math.hypot(targets[i].u - trk.u, targets[i].v - trk.v)
                    if d > 28.:
                        continue
                    bit = 1 << j
                    for mask, (cost, pairs) in previous:
                        if mask & bit:
                            continue
                        if (mask | bit) not in plans or cost + d < plans[mask | bit][0]:
                            plans[mask | bit] = (cost + d, pairs + ((i, tid),))
            best = min(plans, key=lambda m: (-m.bit_count(), plans[m][0]))
            matches.update(plans[best][1])
        return matches

    def _associate_tracks(self, targets: list[DetectedTarget], step: int, is_clean_view: bool) -> list[DetectedTarget]:
        """Match before updating any track so detector order cannot transfer retry penalties."""
        matches = self._match_tracks(targets)
        matched_tids: set[str] = set()
        for i, det in enumerate(targets):
            best_tid = matches.get(i)
            if best_tid is not None:
                trk = self.tracks[best_tid]
                trk.u = det.u
                trk.v = det.v
                trk.est_x = det.est_x
                trk.est_y = det.est_y
                trk.est_height = det.est_height
                trk.est_level = det.est_level
                trk.last_seen_step = step
                trk.seen_frames += 1
                trk.occluded = False
                trk.missing_clean_scans = 0
                det.track_id = best_tid
                matched_tids.add(best_tid)
            else:
                tid = f"trk_{det.color}_{self._track_counter}"
                self._track_counter += 1
                self.tracks[tid] = TrackedItem(
                    track_id=tid,
                    color=det.color,
                    kind=det.kind,
                    u=det.u,
                    v=det.v,
                    est_x=det.est_x,
                    est_y=det.est_y,
                    est_height=det.est_height,
                    est_level=det.est_level,
                    last_seen_step=step,
                )
                det.track_id = tid
                matched_tids.add(tid)

        # Mark unseen tracks occluded (never draw stale masks for them!). Prune only after repeated clean scans.
        stale_tids = []
        for tid, trk in self.tracks.items():
            if tid not in matched_tids:
                trk.occluded = True
                if is_clean_view:
                    trk.missing_clean_scans += 1
                    if trk.missing_clean_scans >= 3:
                        stale_tids.append(tid)
        for tid in stale_tids:
            self.tracks.pop(tid, None)
        return targets

    def _audit_placed_cups_on_clean_scan(self, front_rgb: np.ndarray, cands: list, step: int, ee_z: float) -> None:
        """If a previously confirmed red-basket cup is visibly missing on 3 clean high views, reopen its slot."""
        if self.held or self._pending_place is not None or ee_z < self.cfg.clear_view_z_m:
            return
        # Skip uniform synthetic test images (zero texture variance)
        if float(front_rgb.std()) < 1.0:
            return
        tabletop = estimate_tabletop_targets(cands, self.placed, counter_start=self._det_counter)
        for color in ("white", "orange"):
            slots = list(self.placed.get(color, []))
            for slot in slots:
                pu, pv = _slot_projection(color, slot, 0)
                y0, y1, x0, x1 = _roi_bounds(pu, pv, half_w=16, half_h=16)
                cand_hit = _candidate_matches_slot(cands, color, pu, pv, "cup")
                cfrac = _roi_color_fraction(front_rgb[y0:y1, x0:x1], color)
                if cand_hit or cfrac >= 0.04 or _is_destination_occluded_by_tabletop(pu, pv, tabletop):
                    self._placed_missing_streak[slot] = 0
                else:
                    streak = self._placed_missing_streak.get(slot, 0) + 1
                    self._placed_missing_streak[slot] = streak
                    if streak >= 3:
                        self.placed[color].remove(slot)
                        self._placed_missing_streak.pop(slot, None)
                        self._emit_event(
                            step,
                            "placed_reopened",
                            ee_z=ee_z,
                            slot=slot,
                            level=0,
                            selection_reason="knocked_or_missing_in_basket",
                        )

    def _bilateral_crowding_cost(self, idx: int, mask: int, scene: list[SceneObject]) -> float:
        """Penalize objects sandwiched between neighbors on both sides so DP peels clusters outside-in."""
        oi = scene[idx]
        has_left = False
        has_right = False
        for j, oj in enumerate(scene):
            if j == idx or not (mask & (1 << j)):
                continue
            dx = oj.x - oi.x
            dy = oj.y - oi.y
            if math.hypot(dx, dy) < 0.135:
                if dx < -0.025:
                    has_left = True
                elif dx > 0.025:
                    has_right = True
            if has_left and has_right:
                return 1.5
        return 0.0

    @staticmethod
    def _stack_blocker(t, targets):
        """Use the same RGB-space reconstruction and radius as the crowding cost."""
        if t.kind != "cup":
            return None
        return next((b for b in targets if b.kind == "bowl" and b.est_level >= 2
                     and math.hypot(b.est_x - t.est_x, b.est_y - t.est_y) < .135), None)

    def _visible_upper_black_rim(self, target, rgb):
        """An established upper rim may disappear from detections when it tilts."""
        if target.kind != "bowl":
            return None
        for trk in self.tracks.values():
            if (trk.color != "black" or trk.seen_frames < 2
                    or trk.est_level != target.est_level + 1
                    or abs(trk.u - target.u) > 12 or not 10 <= target.v - trk.v <= 22):
                continue
            # Inspect the current unmasked frame, above the lower rim.
            y0, y1, x0, x1 = _roi_bounds(trk.u, trk.v, half_w=16, half_h=4)
            if _roi_color_fraction(rgb[y0:y1, x0:x1], "black") >= .65:
                return trk
        return None

    def _possible_basket_rim(self, target):
        # A wrong-color transfer can leave a visible rim one level above
        # the committed stack. Never discard it solely by 2D projection.
        if target.kind != "bowl":
            return False
        n = len(self.placed.get(target.color, ()))
        if not 0 < n < 4:
            return False
        u, v = _slot_projection(target.color, f"slot/{target.color}/0", n)
        return abs(target.u - u) <= 18 and abs(target.v - v) <= 11

    def _select_next_target(self, targets: list[DetectedTarget]) -> tuple[DetectedTarget, str, str]:
        if not self.risk_dp or self.mode != "dp" or len(targets) <= 1:
            return self._rank_targets(targets)
        # Match the servo's cup projection for planning only. Keep original
        # detections for inventory, gripper verification and mask tracking.
        scene = []
        for t in targets:
            if t.kind == "cup":
                x, y = unproject_to_z(t.u, t.v, L.TABLE_Z + .062)
                t = replace(t, est_x=x, est_y=y)
            scene.append(t)
        pick, branch, reason = self._rank_targets(scene)
        return next(t for t, p in zip(targets, scene) if p is pick), branch, reason

    def _rank_targets(self, targets: list[DetectedTarget]) -> tuple[DetectedTarget, str, str]:
        if len(targets) == 1:
            t0 = targets[0]
            trk = self.tracks.get(t0.track_id)
            if trk is not None and trk.consec_fails >= 2:
                trk.consec_fails = 0
                return t0, "single", "last_object_relocalize"
            return t0, "single", "only_candidate"

        # Prefer tracks with consec_fails < 2 when alternatives exist (avoid infinite same-target loop).
        fresh_pool = [t for t in targets if self._consec_fail_count(t) < 2]
        pool = fresh_pool if fresh_pool else targets
        reason = "defer_consec_fails" if (fresh_pool and len(fresh_pool) < len(targets)) else "dp_optimal"

        clear = targets
        if self.mode == "dp":
            # Prefer a distinct tabletop candidate before retry deferral can
            # make an ambiguous basket rim the only remaining fresh track.
            clear = [t for t in targets if not self._possible_basket_rim(t)]
            if clear and len(clear) < len(targets):
                pool = [t for t in clear if self._consec_fail_count(t) < 2] or clear
                reason = "defer_possible_basket_rim"

        if self.mode == "fixed":
            chosen = min(
                pool,
                key=lambda t: (self._fail_count(t), -t.est_height, math.hypot(t.est_x - 7.0, t.est_y - 2.4), t.u),
            )
            return chosen, "fixed", reason

        # Retry deferral changes eligibility, not the geometry of the table.
        # Ambiguous basket rims are not known tabletop obstacles.
        visible = clear or targets
        eligible = {id(t) for t in pool}
        obstacles = [t for t in visible if id(t) not in eligible]
        scene = [
            SceneObject(t.uid, t.est_x, t.est_y, t.est_height, fail_count=self._fail_count(t))
            for t in pool + obstacles
        ]
        n = len(pool)
        full_mask = (1 << n) - 1
        static_mask = ((1 << len(scene)) - 1) ^ full_mask
        anchors = ((7.0, 2.75), (6.71, 2.685), (7.23, 2.705))
        travel = [[self.travel_weight * math.hypot(t.est_x - x, t.est_y - y)
                   for t in pool] for x, y in anchors]
        bins = [int(t.kind == "cup") for t in pool]

        def ext_cost(i: int, mask: int) -> float:
            mask |= static_mask
            return self._dp.step_cost(i, mask, scene) + self._bilateral_crowding_cost(i, mask, scene)

        # After a failed high stack, avoid sweeping through it to reach a cup
        # if another fresh, unobstructed target exists.
        choices = range(n)
        failed_stacks = [t for t in visible if t.kind == "bowl" and t.est_level >= 2
                         and self._fail_count(t)]
        if failed_stacks:
            blocked = {i for i in choices if self._stack_blocker(pool[i], failed_stacks)}
            safe = [i for i in choices if i not in blocked and not self._fail_count(pool[i])]
            if blocked and safe:
                choices = safe
                reason = "prefer_clear_after_stack_failure"
            elif blocked:
                # Do not let the first-failure penalty send a fresh cup pick
                # through the adjacent stack. Give its top one more chance.
                retry = [i for i, t in enumerate(pool)
                         if self._fail_count(t) == 1 and t.est_level >= 2
                         and any(not self._fail_count(pool[j]) and self._stack_blocker(pool[j], [t])
                                 for j in blocked)]
                if retry:
                    choices = retry
                    reason = "retry_blocker_before_cup"
                elif self.risk_dp:
                    # A clear second attempt is cheaper than sweeping through a
                    # failed stack. Never exclude a cup when it is the only way forward.
                    clear_retry = [i for i in choices if i not in blocked and self._fail_count(pool[i]) == 1
                                   and not self._stack_blocker(pool[i], visible) and pool[i].est_level < 2]
                    if clear_retry:
                        choices = clear_retry
                        reason = "retry_clear_before_blocked_cup"


        def first_cost(i):
            return 100.0 * scene[i].fail_count + ext_cost(i, full_mask) + travel[self._last_bin][i]

        if n > 12:
            return pool[min(choices, key=first_cost)], "dp_greedy", reason

        # Each subset has two possible starting baskets. Share geometry
        # evaluation between both, just as the expert uses the previous bin.
        dp = [(0.0, 0.0)] * full_mask
        for mask in range(1, full_mask):
            green = red = math.inf
            m = mask
            while m:
                bit = m & -m
                i = bit.bit_length() - 1
                m ^= bit
                cost = ext_cost(i, mask) + dp[mask ^ bit][bins[i]]
                green = min(green, cost + travel[1][i])
                red = min(red, cost + travel[2][i])
            dp[mask] = (green, red)
        best = min(choices, key=lambda i: first_cost(i) + dp[full_mask ^ (1 << i)][bins[i]])
        return pool[best], "dp_exact", reason

    def _verify_destination_rgb(
        self,
        front_rgb: np.ndarray,
        pre_rgb: np.ndarray | None,
        color: str,
        kind: str,
        slot: str,
        level: int,
        cands: list,
        pre_had_cand: bool,
    ) -> tuple[str, dict]:
        """Pure-RGB destination confirmation: requires real destination evidence (never commits blind)."""
        pu, pv = _slot_projection(color, slot, level)
        y0, y1, x0, x1 = _roi_bounds(pu, pv, half_w=18, half_h=16)
        roi_now = front_rgb[y0:y1, x0:x1]
        roi_delta = (
            float(np.abs(roi_now.astype(np.float32) - pre_rgb[y0:y1, x0:x1].astype(np.float32)).mean())
            if pre_rgb is not None
            else 0.0
        )
        gap = _slot_projection(color, slot, level - 1)[1] - pv if kind == "bowl" and level else None
        cand_hit = _candidate_matches_slot(cands, color, pu, pv, kind, layer_gap=gap)
        color_frac = _roi_color_fraction(roi_now, color)
        detail = dict(
            pu=round(pu, 1),
            pv=round(pv, 1),
            roi_delta=round(roi_delta, 2),
            cand_hit=cand_hit,
            color_frac=round(color_frac, 3),
            pre_had_cand=pre_had_cand,
        )

        if level == 0:
            # First bowl or cup slot: either fresh candidate at slot OR clear visual change + color consistency.
            if cand_hit and (not pre_had_cand or roi_delta >= 5.0):
                return "confirmed", detail
            if pre_rgb is not None and roi_delta >= 10.0 and color_frac >= 0.08:
                return "confirmed", detail
            return "uncertain", detail

        # Same-color bowl stacking (level > 0): must confirm change at the NEW elevated rim height,
        # not merely see the lower bowl from level - 1!
        uy0, uy1, ux0, ux1 = _roi_bounds(pu, pv, half_w=16, half_h=10)
        upper_now = front_rgb[uy0:uy1, ux0:ux1]
        upper_delta = (
            float(np.abs(upper_now.astype(np.float32) - pre_rgb[uy0:uy1, ux0:ux1].astype(np.float32)).mean())
            if pre_rgb is not None
            else 0.0
        )
        upper_cfrac = _roi_color_fraction(upper_now, color)
        detail["upper_delta"] = round(upper_delta, 2)
        detail["upper_cfrac"] = round(upper_cfrac, 3)
        # A lower rim alone contradicts the new height, even if lighting changed.
        if gap is not None and not cand_hit and _candidate_matches_slot(cands, color, pu, pv + gap, kind, layer_gap=gap):
            detail["lower_rim_only"] = True
            return "uncertain", detail
        if cand_hit and (not pre_had_cand or upper_delta >= 5.0):
            return "confirmed", detail
        if pre_rgb is not None and upper_delta >= 11.0 and upper_cfrac >= 0.08:
            return "confirmed", detail
        return "uncertain", detail

    def _commit_placed(
        self,
        step: int,
        color: str,
        kind: str,
        slot: str,
        level: int,
        track_id: str,
        ee_z: float,
        finger_opening_m: float,
        *,
        evidence: tuple[str, dict],
        outcome_tag: str = "confirmed",
    ) -> None:
        """Commit ONE confirmed placement to `self.placed` (guarded against duplicates & overflow)."""
        if evidence[0] != "confirmed" or not evidence[1]:
            self.unconfirmed_commits += 1
            return
        used = self.placed.setdefault(color, [])
        if len(used) >= 4:
            return
        if kind == "cup" and slot in used:
            return
        if self.first_pass and kind == "cup" and "settled_frames" not in evidence[1]:
            if slot not in self._settling and slot not in self._unstable_slots:
                self._settling[slot] = (step, track_id, evidence[1], [])
                self._emit_event(step, "cup_settling", track_id=track_id, slot=slot)
            return
        used.append(slot)
        self._last_bin = 1 if kind == "bowl" else 2
        self.place_outcomes[outcome_tag] = self.place_outcomes.get(outcome_tag, 0) + 1
        self.last_place_outcome = outcome_tag
        self.tracks.pop(track_id, None)
        self._emit_event(
            step,
            "place_confirmed",
            ee_z=ee_z,
            finger_opening_m=finger_opening_m,
            track_id=track_id,
            slot=slot,
            level=level,
            place_outcome=outcome_tag,
            committed=True,
        )
        self.last_event["rgb_evidence"] = evidence[1]

    def _observe_cups(self, step, rgb, ee_z, opening):
        # Sample unmarked frames while the next Pick proceeds. Never recycle
        # a disputed slot on the strength of a transient occlusion.
        for slot, (start, tid, detail, samples) in list(self._settling.items()):
            if step <= start:
                continue
            color = slot.split("/")[1]
            y, Y, x, X = _roi_bounds(detail["pu"], detail["pv"], half_w=18, half_h=16)
            samples.append(_roi_color_fraction(rgb[y:Y, x:X], color))
            if len(samples) < 16:
                continue
            del self._settling[slot]
            final = float(np.median(samples[-4:]))
            audit = dict(detail, settled_frames=len(samples), final_fraction=round(final, 3))
            if final < .08 or detail["color_frac"] - final > .20:
                self._unstable_slots.add(slot)
                self._emit_event(step, "cup_unresolved", track_id=tid, slot=slot)
                self.last_event["rgb_evidence"] = audit
            else:
                self._commit_placed(step, color, "cup", slot, 0, tid, ee_z, opening,
                                    evidence=("confirmed", audit))

    def _orange_neighbor(self, pend, rgb, cands, observations):
        """Locate a newly occupied adjacent orange slot without awarding a placement."""
        if pend.color != "orange" or not pend.released_cleanly or pend.pre_rgb is None:
            return ""
        tabletop = estimate_tabletop_targets(cands, self.placed, counter_start=self._det_counter)
        def orange_fraction(frame, u, v):
            # Upper cup wall; require green above blue to reject the red basket.
            x, y = round(u), round(v)
            patch = frame[y-11:y+3, x-14:x+15].astype(np.int16)
            r, g, b = patch.transpose(2, 0, 1)
            return np.mean((r > 135) & (r-g > 15) & (g-b > 25))

        hits = []
        for col in range(4):
            slot = f"slot/orange/{col}"
            u, v = _slot_projection("orange", slot, 0)
            after = float(orange_fraction(rgb, u, v))
            before = float(orange_fraction(pend.pre_rgb, u, v))
            hidden = _is_destination_occluded_by_tabletop(u, v, tabletop)
            observations.append(dict(col=col, before=round(before, 3), after=round(after, 3), hidden=hidden))
            if after < .50 or before > .10 or hidden:
                continue
            hits.append(slot)
        if len(hits) != 1 or abs(int(hits[0][-1]) - int(pend.cue.slot[-1])) != 1:
            return ""
        slot = hits[0]
        if (slot in self.placed.get("orange", []) or slot in self._reserved
                or slot in self._settling or slot in self._unstable_slots):
            return ""
        return slot

    def _resolve_pending_place(
        self,
        step: int,
        front_rgb: np.ndarray,
        ee_xyz: tuple[float, float, float],
        finger_opening_m: float,
    ) -> bool:
        """Resolve an unoccluded destination re-check after retreat. Returns True while still waiting."""
        pend = self._pending_place
        if pend is None:
            return False
        if ee_xyz[2] < self.cfg.clear_view_z_m:
            self.action_mode = "noop"
            return True
        cands = list(self.detector.candidates(front_rgb))
        verdict, detail = self._verify_destination_rgb(
            front_rgb,
            pend.pre_rgb,
            pend.color,
            pend.kind,
            pend.cue.slot,
            pend.cue.level,
            cands,
            pend.pre_had_cand,
        )
        pend.checks += 1
        if verdict == "confirmed":
            self._commit_placed(
                step,
                pend.color,
                pend.kind,
                pend.cue.slot,
                pend.cue.level,
                pend.track_id,
                ee_xyz[2],
                finger_opening_m,
                evidence=(verdict, detail),
            )
            self._pending_place = None
            return False

        observations = []
        neighbor = self._orange_neighbor(pend, front_rgb, cands, observations)
        if observations:
            self._emit_event(step, "orange_slot_scan", slot=pend.cue.slot, track_id=pend.track_id)
            self.last_event.update(columns=observations, neighbor=neighbor)
        pend.neighbor_frames = pend.neighbor_frames + 1 if neighbor and pend.neighbor_slot == neighbor else int(bool(neighbor))
        pend.neighbor_slot = neighbor
        if pend.checks >= self.cfg.pending_place_wait_frames and pend.neighbor_frames >= 3:
            # Occupancy is not evidence of an upright, successful transfer.
            self._unstable_slots.add(neighbor)
            self._emit_event(step, "cup_neighbor_blocked", slot=neighbor, track_id=pend.track_id)
            self.last_event.update(requested_slot=pend.cue.slot, observed_frames=pend.neighbor_frames)

        # A hidden slot cannot be committed, but must not be reused either.
        if pend.checks >= self.cfg.pending_place_wait_frames:
            pu, pv = _slot_projection(pend.color, pend.cue.slot, pend.cue.level)
            tabletop = estimate_tabletop_targets(cands, self.placed, counter_start=self._det_counter)
            if _is_destination_occluded_by_tabletop(pu, pv, tabletop):
                self._reserved[pend.cue.slot] = pend
                self._pending_place = None
                self._emit_event(step, "slot_reserved", slot=pend.cue.slot, track_id=pend.track_id)
                return False
        if pend.checks >= self.cfg.pending_place_wait_frames:
            # Visual confirmation failed even on unoccluded clear high view: do NOT commit to placed!
            self.place_outcomes["unconfirmed_failed"] += 1
            self.last_place_outcome = "unconfirmed_failed"
            self._emit_event(
                step,
                "place_unconfirmed_failed",
                ee_z=ee_xyz[2],
                finger_opening_m=finger_opening_m,
                track_id=pend.track_id,
                slot=pend.cue.slot,
                level=pend.cue.level,
                place_outcome="unconfirmed_failed",
                committed=False,
            )
            self._pending_place = None
            return False
        self.action_mode = "noop"
        return True

    def _acquire_pick(
        self,
        rgb: np.ndarray,
        step: int,
        ee_z: float,
        finger_opening_m: float,
    ) -> bool:
        is_clean_view = ee_z >= self.cfg.clear_view_z_m and self._pending_place is None
        cands = list(self.detector.candidates(rgb))
        if is_clean_view and self._reserved:
            tabletop = estimate_tabletop_targets(cands, self.placed, counter_start=self._det_counter)
            for slot, pend in list(self._reserved.items()):
                pu, pv = _slot_projection(pend.color, slot, pend.cue.level)
                if _is_destination_occluded_by_tabletop(pu, pv, tabletop):
                    continue
                evidence = self._verify_destination_rgb(
                    rgb, pend.pre_rgb, pend.color, pend.kind, slot, pend.cue.level, cands, pend.pre_had_cand)
                if evidence[0] == "confirmed":
                    self._commit_placed(step, pend.color, pend.kind, slot, pend.cue.level,
                                        pend.track_id, ee_z, finger_opening_m, evidence=evidence)
                    del self._reserved[slot]
        self._audit_placed_cups_on_clean_scan(rgb, cands, step, ee_z)
        raw_targets = estimate_tabletop_targets(cands, self.placed, counter_start=self._det_counter)
        self._det_counter += len(raw_targets)

        if self.tilted_rim and is_clean_view and self._gray_sites:
            from color16.tilted_rim import tilted_gray

            # Only the visible top may be cued. Leave all destination checks on the original RGB.
            recovered = estimate_tabletop_targets(tilted_gray(rgb, self._gray_sites), self.placed,
                                                  counter_start=self._det_counter)
            self._det_counter += len(recovered)
            for top in recovered:
                column = [t for t in raw_targets if t.kind == "bowl" and abs(t.u-top.u) <= 18]
                if any(t.v < top.v + 10 for t in column):
                    continue
                covered = {t.uid for t in column if t.v <= top.v + 24}
                raw_targets = [t for t in raw_targets if t.uid not in covered]
                raw_targets.append(top)
                self._emit_event(step, "tilted_rim", ee_z=ee_z)
                self.last_event.update(uv=[top.u, top.v], covered=len(covered))

        # Filter out colors whose 4 destination slots/levels are already confirmed full!
        targets = [t for t in raw_targets if self._next_slot_and_level(t.color)[0] is not None]
        targets = self._associate_tracks(targets, step, is_clean_view)
        self._update_online_cup_counts(targets)
        if self.first_pass:
            ranked = [(self._site_failures(t, raw_targets), t) for t in targets]
            fresh = [t for n, t in ranked if n == 0]
            targets = fresh or [t for n, t in ranked if n == 1]
            self._retry_site = not fresh and bool(targets)
        self.last_targets = list(raw_targets if self.first_pass else targets)
        self._last_n_candidates = len(targets)

        if not targets:
            self.action_mode = "noop"
            # Only accumulate empty-table evidence on clean, high, unobstructed views with no pending items.
            if self._settling or not is_clean_view or any(t.occluded for t in self.tracks.values()):
                self._empty_scans = 0
            else:
                self._empty_scans += 1
                if self._empty_scans >= 12:
                    if self._unstable_slots or self._reserved or raw_targets or any(
                        len(self.placed.get(c, [])) < n for c, n in self._known_cups.items()
                    ):
                        self.stop_reason = "unresolved_inventory"
                        if self.first_pass and raw_targets and all(
                            self._site_failures(t, raw_targets) >= 2 for t in raw_targets
                        ):
                            self.stop_reason = "unchanged_grasp_sites"
                        self._emit_event(step, "episode_blocked", selection_reason=self.stop_reason)
                        return False
                    if self.continuous:
                        if self._empty_scans == 12:
                            self._emit_event(step, "waiting_for_arrival", ee_z=ee_z)
                        return False
                    self._done = True
                    self._emit_event(
                        step,
                        "episode_done",
                        ee_z=ee_z,
                        finger_opening_m=finger_opening_m,
                        n_candidates=0,
                        selection_reason="clean_empty_table_12",
                    )
            return False

        self._empty_scans = 0
        if self.mode == "dp" and len(targets) > 1:
            ranked = [(t, self._visible_upper_black_rim(t, rgb)) for t in targets]
            clear = [t for t, upper in ranked if upper is None]
            if clear and len(clear) < len(targets):
                for t, upper in ranked:
                    if upper is not None:
                        self._emit_event(step, "defer_lower_rim", track_id=t.track_id,
                                         selection_reason="upper_rim_visible", ee_z=ee_z)
                        self.last_event.update(upper=upper.track_id, uv=[float(t.u), float(t.v)],
                                               upper_uv=[float(upper.u), float(upper.v)])
                targets = clear
        if self.stack_clearance and self.mode == "dp":
            # Defer nearby cups only when their blocking stack can actually be picked.
            # Keep all tracks in last_targets for obstacle sensing and inventory.
            clear = []
            for target in targets:
                blocker = self._stack_blocker(target, targets)
                if blocker is None:
                    clear.append(target)
                else:
                    self._emit_event(step, "defer_near_stack", track_id=target.track_id,
                                     selection_reason="stack_clearance", ee_z=ee_z)
                    self.last_event.update(blocker=blocker.track_id, level_est=int(blocker.est_level),
                                           separation_m=round(math.hypot(target.est_x - blocker.est_x,
                                                                         target.est_y - blocker.est_y), 4))
            targets = clear
        chosen, sel_branch, sel_reason = self._select_next_target(targets)
        slot, level = self._next_slot_and_level(chosen.color)
        if slot is None:
            self.action_mode = "noop"
            return False

        self._pick_rescan_z = None
        self._pick_grace = 0
        self._refreshes = 0
        self._refresh_at = None
        if self.first_pass:
            self._prior_neighbors = self._neighbors(chosen, raw_targets)
        self.active = chosen
        if self.tilted_rim and chosen.color == "gray":
            self._gray_sites.append((chosen.u, chosen.v))
            self._gray_sites = self._gray_sites[-4:]
        self._arrival = None
        self._closing_started = False
        remember = chosen.color == "orange" or (self.lift_check and chosen.kind == "cup")
        self._orange_pick_rgb = rgb.copy() if self.verify_grip and remember else None
        self.held = False
        self._locked_slot = slot
        self._locked_level = level
        self.active_cue = Cue(f"Pick the {chosen.kind}.", chosen.uid, chosen.uid, slot, level)
        self._stage_steps = 0
        self._pick_confirm = 0
        self._grip_votes = 0
        self._lift_identity = None
        self._lift_uv = None
        self._place_confirm = 0
        self._empty_confirm = 0
        self._low_empty_confirm = 0
        self._wrong_grasp_confirm = 0
        self._holding_timeouts = 0
        self.action_mode = "policy"
        self.cache_reset_reason = "acquire_pick"
        self._last_selection_branch = sel_branch
        self._last_selection_reason = sel_reason
        self.revision += 1
        if self._visibility_cls is not None:
            self._tracker = self._visibility_cls(self.detector, chosen.color, rgb, chosen.mask)
        else:
            self._tracker = None
        self.switches.append(
            dict(
                step=step,
                text=self.active_cue.text,
                target=chosen.uid,
                track_id=chosen.track_id,
                color=chosen.color,
                slot=slot,
                level=level,
            )
        )
        self._emit_event(
            step,
            "acquire_pick",
            ee_z=ee_z,
            finger_opening_m=finger_opening_m,
            track_id=chosen.track_id,
            text=self.active_cue.text,
            slot=slot,
            level=level,
            n_candidates=len(targets),
            selection_branch=sel_branch,
            selection_reason=sel_reason,
            mask_valid=bool(self.mask_enabled),
            cache_reset_reason="acquire_pick",
        )
        self.last_event.update(target_uv=[float(chosen.u), float(chosen.v)],
                               est_level=int(chosen.est_level), prior_fails=self._fail_count(chosen),
                               consecutive_fails=self._consec_fail_count(chosen))
        if self.first_pass:
            self.last_event.update(retry_site=self._retry_site, neighbors=self._prior_neighbors)
        return True

    def _nearby_white_grasp(self, front, wrist, opening):
        """Reject a black-bowl cue only on consistent evidence of lifting a nearby white cup."""
        src = self.active
        if (src is None or src.color != "black" or wrist is None or wrist.shape != (480, 640, 3)
                or not .004 <= opening <= .0057):
            return None
        cups = [t for t in self.last_targets if t.color == "white"
                and math.hypot(t.est_x - src.est_x, t.est_y - src.est_y) < .135]
        if len(cups) != 1 or _roi_color_fraction(front[src.mask], "black") < .80:
            return None
        # A cup fills one side of the jaw view. Ignore the warm tabletop and
        # require substantial neutral, bright surface even in partial shadow.
        def bright_fraction(patch):
            return float(np.mean((patch.mean(axis=2) > 148) & (np.ptp(patch, axis=2) < 25)))

        if max(bright_fraction(wrist[334:430, x:x+110]) for x in (170, 360)) < .90:
            return None
        cup = cups[0]
        for cand in self.detector.candidates(front):
            if cand.color == "white" and np.any(cand.mask):
                u, v = _mask_centroid(cand.mask)
                if math.hypot(u - cup.u, v - cup.v) <= 10:
                    return None
        return cup

    def _cup_target_black_lift(self, front, wrist, opening):
        """Require a dark grasp, the original cup, and one newly exposed lower rim."""
        src = self.active
        if (src is None or src.kind != "cup" or wrist is None or wrist.shape != (480, 640, 3)
                or not .0065 <= opening <= .0085):
            return None
        bowls = [t for t in self.last_targets if t.color == "black" and t.est_level > 0
                 and math.hypot(t.est_x - src.est_x, t.est_y - src.est_y) < .135]
        if len(bowls) != 1:
            return None
        def dark_grasp(patch):
            dark = _roi_color_fraction(patch, "black")
            if src.color == "orange":
                return dark >= .65
            # A tilted black rim can expose its lighter inner wall. Require
            # a dark core and a larger neutral shadow on the same jaw side.
            shadow = (patch.max(axis=2) < 110) & (np.ptp(patch, axis=2) < 45)
            return dark >= .35 and shadow.mean() >= .70

        if not any(dark_grasp(wrist[245:390, x:x+170]) for x in (75, 395)):
            return None
        top = bowls[0]
        cup_present = lower_rim = False
        for cand in self.detector.candidates(front):
            if not np.any(cand.mask):
                continue
            u, v = _mask_centroid(cand.mask)
            if cand.color == src.color and math.hypot(u-src.u, v-src.v) <= 8:
                cup_present = True
            if cand.color in ("black", "gray") and abs(u-top.u) <= 10:
                if abs(v-top.v) <= 7:
                    return None
                if 10 <= v-top.v <= 22:
                    lower_rim = True
        return top if cup_present and lower_rim else None

    def _tilted_black_lift(self, front, wrist, opening):
        """Confirm a dark bowl above the table when the lower rim is occluded."""
        import cv2

        src, before = self.active, self._orange_pick_rgb
        if (src is None or src.kind != "cup" or before is None or wrist is None
                or wrist.shape != (480, 640, 3) or not .0065 <= opening <= .0085):
            return None
        if (_roi_color_fraction(wrist[285:355, 245:395], "black") < .22
                or max(_roi_color_fraction(wrist[245:390, x:x+170], "black")
                       for x in (75, 395)) < .38):
            return None

        def dark(frame):
            patch = frame[161:225, max(0, round(src.u)-85):round(src.u)+85]
            return (patch.max(axis=2) < 75) & (np.ptp(patch, axis=2) < 45)

        # Reject an unchanged basket, thin jaw shadows and a missing source cup.
        delta = (dark(front) & ~dark(before)).astype(np.uint8)
        stats = cv2.connectedComponentsWithStats(delta)[2][1:]
        if not any(w >= 45 and h >= 15 and area >= 650 for _, _, w, h, area in stats):
            return None
        if not any(c.color == src.color and c.mask.any()
                   and math.dist(_mask_centroid(c.mask), (src.u, src.v)) <= 8
                   for c in self.detector.candidates(front)):
            return None
        uid = f"lift_black_{src.uid}"
        return replace(src, uid=uid, track_id=uid, color="black", kind="bowl",
                       est_height=.055, est_level=0, mask=np.zeros_like(src.mask))

    def _orange_gray_lift(self, front, wrist, opening):
        """Detect a lifted gray upper bowl even when its original rim was missed."""
        src = self.active
        before = self._orange_pick_rgb
        if (src is None or src.color != "orange" or before is None
                or wrist is None or wrist.shape != (480, 640, 3)
                or not .0065 <= opening <= .0085):
            return None
        if max(_roi_color_fraction(wrist[245:390, x:x+170], "gray") for x in (75, 395)) < .85:
            return None
        detected = estimate_tabletop_targets(self.detector.candidates(front), self.placed)
        if not any(t.color == "orange" and math.hypot(t.u-src.u, t.v-src.v) <= 8 for t in detected):
            return None
        nearby = [t for t in detected if t.kind == "bowl"
                  and math.hypot(t.est_x-src.est_x, t.est_y-src.est_y) < .135]
        if len(nearby) != 1 or nearby[0].color != "gray" or nearby[0].est_level != 0:
            return None
        lower = nearby[0]
        # One layer above the exposed rim must have changed from gray to clear.
        y, Y, x, X = _roi_bounds(lower.u, lower.v - 16, half_w=12, half_h=3)
        if (_roi_color_fraction(before[y:Y, x:X], "gray") < .80
                or _roi_color_fraction(front[y:Y, x:X], "gray") > .20):
            return None
        # The remaining bowl keeps its own track. Only the held object's
        # kind and destination are needed for Place; never draw a stale mask.
        uid = f"lift_gray_{src.uid}"
        return replace(lower, uid=uid, track_id=uid, est_level=1, est_height=.110,
                       v=lower.v - 16, mask=np.zeros_like(lower.mask))

    def _nearby_gray_grasp(self, front, wrist, opening):
        """Conservative white-cup/gray-bowl mismatch check at the lift boundary."""
        src = self.active
        if (src is None or src.color != "white" or wrist is None or wrist.shape != (480, 640, 3)
                or not .0065 <= opening <= .0085):
            return None
        # 838 expert cup transitions had widths <= 5.67 mm. Never route by width alone.
        nearby = [t for t in self.last_targets if t.kind == "bowl"
                  and math.hypot(t.est_x - src.est_x, t.est_y - src.est_y) < .135]
        if len(nearby) != 1 or nearby[0].color != "gray":
            return None
        roi = wrist[330:440, 190:450]
        if _roi_color_fraction(roi, "gray") < .80 or _roi_color_fraction(roi, "white") > .12:
            return None
        # Require a fresh same-color detection at the original source, even if
        # the training tracker dropped the overlay under arm occlusion.
        for cand in self.detector.candidates(front):
            if cand.color == src.color and np.any(cand.mask):
                u, v = _mask_centroid(cand.mask)
                if math.hypot(u - src.u, v - src.v) <= 8:
                    return nearby[0]
        return None

    def _enter_place(self, step: int, front_rgb: np.ndarray | None = None, ee_z: float = 0.0, finger_opening_m: float = 0.0) -> None:
        assert self.active is not None and self.active_cue is not None
        # Preserve the exact destination slot & level locked at Pick selection (P0-B).
        if self._locked_slot is not None:
            slot, level = self._locked_slot, self._locked_level
        else:
            slot, level = self._next_slot_and_level(self.active.color)
            if slot is None:
                slot = self.active_cue.slot
                level = self.active_cue.level
        if self.active.kind == "bowl" and level > 0:
            text = "Stack the bowl."
            target = f"{self.active.color}_stack_{level - 1}"
        else:
            text = f"Place the {self.active.kind}."
            target = slot
        self.held = True
        self.active_cue = Cue(text, target, self.active.uid, slot, level)
        self._stage_steps = 0
        self._place_confirm = 0
        self._opened_over_basket_frames = 0
        self._holding_timeouts = 0
        self._tracker = None
        self._place_pre_rgb = front_rgb.copy() if front_rgb is not None else None
        if front_rgb is not None:
            pu, pv = _slot_projection(self.active.color, slot, level)
            pre_cands = list(self.detector.candidates(front_rgb))
            gap = _slot_projection(self.active.color, slot, level - 1)[1] - pv if level else None
            self._place_pre_had_cand = _candidate_matches_slot(
                pre_cands, self.active.color, pu, pv, self.active.kind, layer_gap=gap)
        else:
            self._place_pre_had_cand = False
        self.action_mode = "policy"
        self.cache_reset_reason = "enter_place"
        self.revision += 1
        self.switches.append(
            dict(
                step=step,
                text=text,
                target=target,
                track_id=self.active.track_id,
                color=self.active.color,
                slot=slot,
                level=level,
            )
        )
        self._emit_event(
            step,
            "enter_place",
            ee_z=ee_z,
            finger_opening_m=finger_opening_m,
            track_id=self.active.track_id,
            text=text,
            slot=slot,
            level=level,
            mask_valid=bool(self.mask_enabled),
            cache_reset_reason="enter_place",
        )

    def _clear_active_for_recovery(self, mode: str, reason: str) -> None:
        self.held = False
        self.active = None
        self.active_cue = None
        self._locked_slot = None
        self._locked_level = 0
        self._tracker = None
        self._stage_steps = 0
        self._pick_confirm = 0
        self._grip_votes = 0
        self._lift_identity = None
        self._lift_uv = None
        self._place_confirm = 0
        self._opened_over_basket_frames = 0
        self._place_pre_rgb = None
        self._place_pre_had_cand = False
        self.action_mode = mode
        self.cache_reset_reason = reason
        self.revision += 1

    def _ee_over_destination_basket(self, ee_xy: tuple[float, float], color: str) -> bool:
        bname = "green" if KINDS[color] == "bowl" else "red"
        bx, by, bw, bd = BINS[bname]
        return (abs(ee_xy[0] - bx) <= bw / 2 + 0.06) and (abs(ee_xy[1] - by) <= bd / 2 + 0.06)

    def step(
        self,
        step_idx: int,
        front_rgb: np.ndarray,
        ee_xyz: tuple[float, float, float],
        finger_opening_m: float,
        *, wrist_rgb: np.ndarray | None = None, lost_alignment: bool = False,
    ) -> tuple[np.ndarray, str, bool]:
        """Process one 30 Hz observation and return `(masked_front_rgb, task_text, switched)`.

        - When `self.action_mode != "policy"` (`"noop"`, `"recover_empty"`, `"recover_holding"`),
          `task_text` is `""` (never a bogus `"Pick the bowl."`) and the caller MUST NOT call Pi0.5.
        - `switched=True` instructs the caller to immediately clear the policy's action chunk cache.
        """
        prev_rev = self.revision
        self._last_mask_valid = False
        if self._done or self.stop_reason:
            self.action_mode = "noop"
            return front_rgb.copy(), "", False

        # If awaiting external physical recovery, stay in recovery mode until caller signals completion.
        if self.action_mode in ("recover_empty", "recover_holding"):
            return front_rgb.copy(), "", False

        if self._settling:
            self._observe_cups(step_idx, front_rgb, ee_xyz[2], finger_opening_m)

        # Resolve any deferred post-retreat visual confirmation before picking next target.
        if self._pending_place is not None:
            still_waiting = self._resolve_pending_place(step_idx, front_rgb, ee_xyz, finger_opening_m)
            if still_waiting:
                return front_rgb.copy(), "", self.revision != prev_rev

        if self.active_cue is None:
            if not self._acquire_pick(front_rgb, step_idx, ee_xyz[2], finger_opening_m):
                return front_rgb.copy(), "", self.revision != prev_rev

        cue = self.active_cue
        assert cue is not None and self.active is not None

        if not self.held:
            # --- PICK STAGE ---
            if self.continuous and self._arrival_near_pick(front_rgb, ee_xyz, finger_opening_m):
                track = self.active.track_id
                self._clear_active_for_recovery("recover_empty", "scene_changed")
                self._emit_event(step_idx, "scene_changed", track_id=track, ee_z=ee_xyz[2],
                                 finger_opening_m=finger_opening_m, cache_reset_reason="scene_changed")
                return front_rgb.copy(), "", True
            holding_obj = (
                self.cfg.grip_empty_min_m < finger_opening_m < self.cfg.grip_closed_max_m
                and ee_xyz[2] >= self.cfg.pick_lift_z_m
                and self._stage_steps >= self.cfg.min_pick_steps
            )
            wrong_grasp = bool(
                self.cfg.enable_semantic_wrong_grasp
                and self.active.kind == "cup"
                and holding_obj
                and self._tracker is not None
                and hasattr(self._tracker, "is_still_present")
                and self._tracker.is_still_present(front_rgb)
            )
            empty_lift = (
                finger_opening_m <= self.cfg.grip_empty_min_m
                and ee_xyz[2] >= self.cfg.pick_lift_z_m + 0.03
                and self._stage_steps >= self.cfg.min_pick_steps + 15
            )
            # Pinched completely shut on empty air (<= 1.2 mm, thinner than any rim) at ANY altitude:
            # eliminates the z=0.93..1.02 dead zone where empty-closed hovers burned 100+ steps to timeout.
            low_empty = (
                finger_opening_m <= self.cfg.low_empty_max_m
                and self._stage_steps >= self.cfg.min_pick_steps + 20
            )
            self._pick_confirm = self._pick_confirm + 1 if (holding_obj and not wrong_grasp) else 0
            self._wrong_grasp_confirm = self._wrong_grasp_confirm + 1 if wrong_grasp else 0
            self._empty_confirm = self._empty_confirm + 1 if empty_lift else 0
            self._low_empty_confirm = self._low_empty_confirm + 1 if low_empty else 0

            alternative = None
            if self.verify_grip and self._pick_confirm:
                if self.active.color == "orange":
                    check = self._cup_target_black_lift
                else:
                    check = self._nearby_white_grasp if self.active.color == "black" else self._nearby_gray_grasp
                alternative = check(front_rgb, wrist_rgb, finger_opening_m)
                if alternative is None and self.active.color == "orange":
                    alternative = self._orange_gray_lift(front_rgb, wrist_rgb, finger_opening_m)
                elif alternative is None and self.active.color == "white":
                    alternative = self._cup_target_black_lift(front_rgb, wrist_rgb, finger_opening_m)
                if alternative is None and self.lift_check:
                    alternative = self._tilted_black_lift(front_rgb, wrist_rgb, finger_opening_m)
            identity = (alternative.color, alternative.track_id) if alternative is not None else None
            uv = (alternative.u, alternative.v) if alternative is not None else None
            if (identity is None or identity != self._lift_identity
                    or (self._lift_uv is not None and math.dist(self._lift_uv, uv) > 8)):
                self._grip_votes = 0
            self._lift_identity = identity
            self._lift_uv = uv
            if alternative is not None:
                self._grip_votes += 1
            if self._pick_confirm >= self.cfg.confirm_frames:
                if self.verify_grip and self.active.color == "orange":
                    self._emit_event(step_idx, "orange_lift_check", track_id=self.active.track_id,
                                     finger_opening_m=finger_opening_m)
                    self.last_event.update(votes=self._grip_votes)
                if alternative is not None and self._grip_votes >= 3:
                    slot, level = self._next_slot_and_level(alternative.color)
                    if slot is None:
                        self.stop_reason = "grasp_destination_unavailable"
                        self.action_mode = "noop"
                        self._emit_event(step_idx, "episode_blocked", selection_reason=self.stop_reason)
                        return front_rgb.copy(), "", True
                    self._emit_event(step_idx, "grasp_reassigned", track_id=alternative.track_id,
                                     slot=slot, level=level, ee_z=ee_xyz[2], finger_opening_m=finger_opening_m)
                    self.last_event.update(original_track=self.active.track_id, votes=self._grip_votes)
                    self.active = alternative
                    self._locked_slot, self._locked_level = slot, level
                self._enter_place(step_idx, front_rgb, ee_xyz[2], finger_opening_m)
                cue = self.active_cue
                assert cue is not None
            else:
                rec_reason = ""
                if self._wrong_grasp_confirm >= self.cfg.confirm_frames + 2:
                    self.wrong_grasp_recoveries += 1
                    rec_reason = "pick_wrong_grasp"
                elif self._empty_confirm >= self.cfg.confirm_frames + 4:
                    rec_reason = "pick_empty_lift"
                elif self._low_empty_confirm >= self.cfg.low_empty_confirm_frames:
                    rec_reason = "pick_low_empty"
                elif (lost_alignment and self.active.kind == "bowl" and self.active.est_level in (2, 3)
                      and self._stage_steps >= 50 and finger_opening_m >= self.cfg.grip_open_min_m
                      and ee_xyz[2] >= L.TABLE_Z + .137 + self.active.est_level * L.BOWL_STACK_STEP + .035):
                    # Leave while the fingers still clear the stack, before a low lateral retreat.
                    rec_reason = "pick_alignment_lost"
                elif self._stage_steps >= self.cfg.max_pick_steps + self._pick_grace:
                    # Keep the tracker clock monotonic. Finish the second half of the
                    # existing 50-action Pick chunk only if the gripper is lifting.
                    progressing = (
                        self._pick_grace == 25 and self._pick_rescan_z is not None
                        and self.cfg.grip_empty_min_m < finger_opening_m < self.cfg.grip_closed_max_m
                        and ee_xyz[2] - self._pick_rescan_z >= 0.025
                    )
                    if progressing:
                        self._pick_grace = 50
                        self._emit_event(step_idx, "pick_lift_progress", ee_z=ee_xyz[2],
                                         finger_opening_m=finger_opening_m, track_id=self.active.track_id,
                                         slot=cue.slot, level=cue.level)
                    else:
                        rec_reason = "pick_timeout"

                if rec_reason == "pick_timeout" and self.cfg.grip_empty_min_m < finger_opening_m < self.cfg.grip_open_min_m:
                    # One bounded re-query with the original Pick and slot. Width alone is not a lift.
                    if self._pick_rescan_z is not None:
                        self.stop_reason = "pick_unresolved_grip"
                        self.action_mode = "noop"
                    else:
                        self._pick_rescan_z = ee_xyz[2]
                        self._pick_grace = 25
                        self.action_mode = "recover_holding"
                        self.recoveries += 1
                    self.revision += 1
                    self.cache_reset_reason = self.stop_reason or "pick_reobserve"
                    self._emit_event(step_idx, "episode_blocked" if self.stop_reason else "pick_reobserve",
                                     ee_z=ee_xyz[2], finger_opening_m=finger_opening_m,
                                     track_id=self.active.track_id, slot=cue.slot, level=cue.level,
                                     recovery_reason=self.cache_reset_reason, cache_reset_reason=self.cache_reset_reason)
                    return front_rgb.copy(), "", True

                if rec_reason:
                    # P1-1: Record failure & request physical recovery FIRST; select next target AFTER recovery!
                    tid = self.active.track_id
                    slot, lvl = cue.slot, cue.level
                    self._record_failure(self.active)
                    self.recoveries += 1
                    if self.first_pass:
                        t = self.active
                        self._failed_sites.append((t.color, t.est_level, t.u, t.v, self._prior_neighbors))
                    self._clear_active_for_recovery("recover_empty", rec_reason)
                    self._emit_event(
                        step_idx,
                        "pick_failed",
                        ee_z=ee_xyz[2],
                        finger_opening_m=finger_opening_m,
                        track_id=tid,
                        slot=slot,
                        level=lvl,
                        cache_reset_reason=rec_reason,
                        recovery_reason=rec_reason,
                    )
                    return front_rgb.copy(), "", True

        else:
            # --- PLACE / STACK STAGE (P0-A strict outcome separation) ---
            over_basket = self._ee_over_destination_basket((ee_xyz[0], ee_xyz[1]), self.active.color)
            if over_basket and finger_opening_m >= self.cfg.grip_open_min_m and self._stage_steps >= 15:
                self._opened_over_basket_frames += 1
            elif finger_opening_m < self.cfg.grip_open_min_m or self._opened_over_basket_frames < 2:
                self._opened_over_basket_frames = 0
            released_in_basket = self._opened_over_basket_frames >= 2
            still_holding = self.cfg.grip_empty_min_m < finger_opening_m < self.cfg.grip_open_min_m
            dropped_early = (
                not over_basket
                and not released_in_basket
                and self._stage_steps >= 20
                and (
                    (finger_opening_m >= self.cfg.grip_open_min_m and ee_xyz[2] >= self.cfg.pick_lift_z_m)
                    or (finger_opening_m <= self.cfg.grip_empty_min_m and ee_xyz[2] >= self.cfg.pick_lift_z_m)
                )
            )
            released_and_retracted = (
                (over_basket or released_in_basket)
                and finger_opening_m >= self.cfg.grip_open_min_m
                and ee_xyz[2] >= self.cfg.place_retreat_z_m
                and self._stage_steps >= self.cfg.min_place_steps
            )
            self._place_confirm = self._place_confirm + 1 if released_and_retracted else 0

            # Priority 1: Dropped outside destination basket -> NEVER commit, recover empty.
            if dropped_early:
                tid = self.active.track_id
                slot, lvl = cue.slot, cue.level
                self.place_outcomes["dropped"] += 1
                self.last_place_outcome = "dropped"
                self.recoveries += 1
                self._clear_active_for_recovery("recover_empty", "place_dropped")
                self._emit_event(
                    step_idx,
                    "place_dropped",
                    ee_z=ee_xyz[2],
                    finger_opening_m=finger_opening_m,
                    track_id=tid,
                    slot=slot,
                    level=lvl,
                    cache_reset_reason="place_dropped",
                    recovery_reason="place_dropped",
                    place_outcome="dropped",
                    committed=False,
                )
                return front_rgb.copy(), "", True

            # Priority 2: Place timeout -> NEVER commit to placed!
            if self._stage_steps >= self.cfg.max_place_steps:
                tid = self.active.track_id
                slot, lvl = cue.slot, cue.level
                if still_holding:
                    self._holding_timeouts += 1
                    if self._holding_timeouts <= self.cfg.max_holding_timeouts:
                        # Keep target & locked destination; clear policy chunk cache & re-observe WITHOUT opening fingers!
                        self.place_outcomes["timeout_holding"] += 1
                        self.last_place_outcome = "timeout_holding"
                        self._stage_steps = 0
                        self._place_confirm = 0
                        self.action_mode = "recover_holding"
                        self.cache_reset_reason = "place_timeout_holding"
                        self.revision += 1
                        self._emit_event(
                            step_idx,
                            "place_timeout_holding",
                            ee_z=ee_xyz[2],
                            finger_opening_m=finger_opening_m,
                            track_id=tid,
                            text=cue.text,
                            slot=slot,
                            level=lvl,
                            cache_reset_reason="place_timeout_holding",
                            recovery_reason="place_timeout_holding",
                            place_outcome="timeout_holding",
                            committed=False,
                        )
                        return front_rgb.copy(), "", True
                    # Exhausted holding timeouts -> explicit failure, NEVER commit!
                    self.place_outcomes["timeout_failed"] += 1
                    self.last_place_outcome = "timeout_failed"
                    self.stop_reason = "place_timeout_failed"
                    self.action_mode = "noop"
                    self.revision += 1
                    self._emit_event(
                        step_idx,
                        "place_timeout_failed",
                        ee_z=ee_xyz[2],
                        finger_opening_m=finger_opening_m,
                        track_id=tid,
                        slot=slot,
                        level=lvl,
                        cache_reset_reason="place_timeout_failed",
                        recovery_reason="place_timeout_failed",
                        place_outcome="timeout_failed",
                        committed=False,
                    )
                    return front_rgb.copy(), "", True

                if over_basket and finger_opening_m >= self.cfg.grip_open_min_m:
                    # Released inside basket near timeout without full retreat -> defer to visual verification!
                    self.place_outcomes["uncertain"] += 1
                    self.last_place_outcome = "uncertain"
                    self._pending_place = PendingPlace(
                        cue=cue,
                        color=self.active.color,
                        kind=self.active.kind,
                        track_id=tid,
                        source_u=self.active.u,
                        source_v=self.active.v,
                        released_cleanly=False,
                        pre_rgb=self._place_pre_rgb,
                        pre_had_cand=self._place_pre_had_cand,
                        created_step=step_idx,
                    )
                    self.recoveries += 1
                    self._clear_active_for_recovery("recover_empty", "place_timeout_verify")
                    self._emit_event(
                        step_idx,
                        "place_uncertain",
                        ee_z=ee_xyz[2],
                        finger_opening_m=finger_opening_m,
                        track_id=tid,
                        slot=slot,
                        level=lvl,
                        cache_reset_reason="place_timeout_verify",
                        recovery_reason="place_timeout_verify",
                        place_outcome="uncertain",
                        committed=False,
                    )
                    return front_rgb.copy(), "", True

                # Empty/open outside basket at timeout -> dropped, never commit!
                self.place_outcomes["dropped"] += 1
                self.last_place_outcome = "dropped"
                self.recoveries += 1
                self._clear_active_for_recovery("recover_empty", "place_timeout_empty")
                self._emit_event(
                    step_idx,
                    "place_dropped",
                    ee_z=ee_xyz[2],
                    finger_opening_m=finger_opening_m,
                    track_id=tid,
                    slot=slot,
                    level=lvl,
                    cache_reset_reason="place_timeout_empty",
                    recovery_reason="place_timeout_empty",
                    place_outcome="dropped",
                    committed=False,
                )
                return front_rgb.copy(), "", True

            # Priority 3: Normal release & retreat confirmed -> verify destination RGB before committing!
            if self._place_confirm >= self.cfg.confirm_frames:
                tid = self.active.track_id
                color = self.active.color
                kind = self.active.kind
                slot, lvl = cue.slot, cue.level
                cands = list(self.detector.candidates(front_rgb))
                verdict, detail = self._verify_destination_rgb(
                    front_rgb,
                    self._place_pre_rgb,
                    color,
                    kind,
                    slot,
                    lvl,
                    cands,
                    self._place_pre_had_cand,
                )
                if verdict == "confirmed":
                    self._commit_placed(step_idx, color, kind, slot, lvl, tid, ee_xyz[2], finger_opening_m, evidence=(verdict, detail))
                    self._clear_active_for_recovery("noop", "place_confirmed")
                    # Immediately acquire next pick cleanly on the unobstructed post-place frame.
                    if not self._acquire_pick(front_rgb, step_idx, ee_xyz[2], finger_opening_m):
                        return front_rgb.copy(), "", True
                    cue = self.active_cue
                    assert cue is not None
                else:
                    # Uncertain (arm/foreground occlusion or ambiguous same-color stack) -> retract to clear view & re-check!
                    self.place_outcomes["uncertain"] += 1
                    self.last_place_outcome = "uncertain"
                    self._pending_place = PendingPlace(
                        cue=cue,
                        color=color,
                        kind=kind,
                        track_id=tid,
                        source_u=self.active.u,
                        source_v=self.active.v,
                        released_cleanly=True,
                        pre_rgb=self._place_pre_rgb,
                        pre_had_cand=self._place_pre_had_cand,
                        created_step=step_idx,
                    )
                    self._clear_active_for_recovery("recover_empty", "place_pending_verify")
                    self._emit_event(
                        step_idx,
                        "place_uncertain",
                        ee_z=ee_xyz[2],
                        finger_opening_m=finger_opening_m,
                        track_id=tid,
                        slot=slot,
                        level=lvl,
                        cache_reset_reason="place_pending_verify",
                        recovery_reason="place_pending_verify",
                        place_outcome="uncertain",
                        committed=False,
                    )
                    return front_rgb.copy(), "", True

        # Render masked front image (exact parity with training overlay!)
        if not self.mask_enabled:
            out_rgb = front_rgb.copy()
            self._last_mask_valid = False
        elif not self.held:
            if self._stage_steps == 0 or self._tracker is None:
                cur_mask = self.active.mask
            else:
                cur_mask = self._tracker.current(front_rgb, self._stage_steps)
            self._last_mask_valid = cur_mask is not None
            out_rgb = overlay(front_rgb, cur_mask) if cur_mask is not None else front_rgb.copy()
        else:
            self._last_mask_valid = True
            out_rgb = overlay(front_rgb, destination_mask(cue, approach=True))

        self.action_mode = "policy"
        # The top of a three/four-bowl stack enters the wrist view early.
        # Reuse the bounded approach refresh only while the fingers are open.
        tall_pick = not self.held and self.active.kind == "bowl" and self.active.est_level >= 2
        if (self.first_pass or tall_pick) and self._pick_rescan_z is None:
            self._refresh_approach(step_idx, ee_xyz, finger_opening_m)
        self._stage_steps += 1
        return out_rgb, cue.text, self.revision != prev_rev
