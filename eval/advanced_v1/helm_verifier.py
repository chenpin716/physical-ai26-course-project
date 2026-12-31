"""HELM-inspired Pure-RGB Verification & Recovery helpers for V1 closed-loop control.

Pure-RGB & proprioception only (zero simulator ground truth):
  1. `verify_bowl_colors`: unified top-rim inner-mouth brightness check across ALL
     detection sources (`v*`, `c*`, `sam*`, `mem*`) to catch gray bowls stacked on
     black bowls that were mislabeled as black.
  2. `can_clean_drop_on_timeout`: checks whether a `release_timeout` occurred while
     the hand is already positioned over the intended destination basket slot, so
     the controller can open stationary, lift straight up, and book the slot rather
     than dragging sideways and double-placing the next item into the same slot.
  3. `post_release_basket_check`: non-blocking post-release pure-RGB diagnostic
     verifying visual presence/change at the target slot (never gates pre-release).
"""

from __future__ import annotations

from copy import copy
import cv2
import numpy as np

from color16 import adv45_dual_mask as dm
from color16.layout import L, SLOTS

_ANGLES32 = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
_RIM_SAMPLE_R = 0.045  # metres: inner mouth ellipse above lower stacked bowl walls

# Calibrated across all 169 bowl picks + 40 bare tabletop patches on 40 tables:
#   - True black bowls (N=86): median 39..82 (max 103), p75 <= 116
#   - True gray bowls (N=80): median 138..193, p75 >= 142, (table_rb - mouth_rb) in [9.0, 34.0]
#   - Mislabeled gray-on-black bowls: median 128..200, p75 152..206, rb_drop in [15.0, 42.0]
#   - Bare tabletop (N=40): (table_rb - patch_rb) in [-10.0, +1.0] (lighting-invariant!)
GRAY_MOUTH_MED_MIN = 118.0
GRAY_MOUTH_P75_MIN = 135.0
GRAY_MOUTH_STRONG_MED_MIN = 108.0
GRAY_MOUTH_STRONG_P75_MIN = 150.0
GRAY_TABLE_RB_DROP_MIN = 6.0
SAME_STACK_M = 0.060


class BowlColorMemory:
    """Pure-RGB per-episode memory preserving confirmed gray top-bowl labels across failed pick retries.

    Cleared immediately for that stack column once the top bowl is confirmed removed, so a lower
    black bowl revealed underneath is never mislabeled as gray.
    """

    def __init__(self) -> None:
        self._confirmed_gray: list[tuple[float, float]] = []

    def record(self, x: float, y: float) -> None:
        for i, (gx, gy) in enumerate(self._confirmed_gray):
            if float(np.hypot(x - gx, y - gy)) < SAME_STACK_M:
                self._confirmed_gray[i] = (float(x), float(y))
                return
        self._confirmed_gray.append((float(x), float(y)))

    def clear_removed(self, x: float, y: float) -> None:
        self._confirmed_gray = [
            (gx, gy) for gx, gy in self._confirmed_gray if float(np.hypot(x - gx, y - gy)) >= SAME_STACK_M
        ]

    def has(self, x: float, y: float) -> bool:
        return any(float(np.hypot(x - gx, y - gy)) < SAME_STACK_M for gx, gy in self._confirmed_gray)


def _tabletop_rb_ref(rgb: np.ndarray) -> float:
    """Median (R - B) of the front bare-tabletop strip for lighting-invariant neutrality check."""
    h, w = rgb.shape[:2]
    y0, y1 = int(h * 0.875), int(h * 0.98)
    x0, x1 = int(w * 0.19), int(w * 0.81)
    strip = rgb[y0:y1, x0:x1].astype(np.float32)
    return float(np.median(strip[..., 0] - strip[..., 2]))


def sample_top_mouth_stats(rgb: np.ndarray, x: float, y: float, level: int) -> tuple[float, float, float] | None:
    """Return `(gray_median, gray_p75, table_rb_drop)` inside a bowl's top mouth in front RGB."""
    z_rim = L.TABLE_Z + 0.054 + int(level) * L.BOWL_STACK_STEP
    pts = np.column_stack(
        [
            float(x) + _RIM_SAMPLE_R * np.cos(_ANGLES32),
            float(y) + _RIM_SAMPLE_R * np.sin(_ANGLES32),
            np.full(len(_ANGLES32), z_rim, dtype=np.float64),
        ]
    )
    try:
        uv = np.rint(dm.project_45(pts)).astype(np.int32)
    except ValueError:
        return None
    h, w = rgb.shape[:2]
    if np.any(uv[:, 0] < 0) or np.any(uv[:, 0] >= w) or np.any(uv[:, 1] < 0) or np.any(uv[:, 1] >= h):
        return None
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [uv], 1)
    pixels = rgb[mask > 0]
    if len(pixels) < 20:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[mask > 0]
    mouth_rb = float(np.median(pixels[:, 0].astype(np.float32) - pixels[:, 2].astype(np.float32)))
    rb_drop = _tabletop_rb_ref(rgb) - mouth_rb
    return float(np.median(gray)), float(np.percentile(gray, 75)), rb_drop


def verify_bowl_colors(
    rgb: np.ndarray,
    targets: list,
    color_memory: BowlColorMemory | None = None,
) -> tuple[list, list[dict]]:
    """Verify upright black-labeled bowls from ALL sources via top-mouth RGB brightness.

    When `color_memory` is provided, records confirmed gray tops and preserves them across
    failed pick retries until that top bowl is confirmed removed.
    Returns `(updated_targets, flips)` without mutating input objects in place.
    """
    out = []
    flips = []
    for t in targets:
        if t.kind == "bowl" and t.color == "black" and getattr(t, "lean", None) is None:
            stats = sample_top_mouth_stats(rgb, t.est_x, t.est_y, int(t.est_level))
            rgb_is_gray = False
            med = p75 = rb_drop = 0.0
            if stats is not None:
                med, p75, rb_drop = stats
                rgb_is_gray = bool(
                    rb_drop >= GRAY_TABLE_RB_DROP_MIN
                    and (
                        (med >= GRAY_MOUTH_MED_MIN and p75 >= GRAY_MOUTH_P75_MIN)
                        or (med >= GRAY_MOUTH_STRONG_MED_MIN and p75 >= GRAY_MOUTH_STRONG_P75_MIN)
                    )
                )
            mem_is_gray = bool(color_memory is not None and color_memory.has(t.est_x, t.est_y))
            if rgb_is_gray or mem_is_gray:
                fixed = copy(t)
                fixed.color = "gray"
                out.append(fixed)
                if color_memory is not None:
                    color_memory.record(t.est_x, t.est_y)
                flips.append(
                    dict(
                        uid=str(t.uid),
                        from_color="black",
                        to_color="gray",
                        level=int(t.est_level),
                        source="rgb" if rgb_is_gray else "retry_memory",
                        mouth_med=round(med, 1),
                        mouth_p75=round(p75, 1),
                        mouth_rb_drop=round(rb_drop, 1),
                    )
                )
                continue
        elif t.kind == "bowl" and t.color == "gray" and getattr(t, "lean", None) is None:
            if color_memory is not None:
                color_memory.record(t.est_x, t.est_y)
        out.append(t)
    return out, flips


def can_clean_drop_on_timeout(
    q: np.ndarray,
    slot_xy: tuple[float, float],
    *,
    max_xy_m: float = 0.12,
    max_tip_z_m: float = 0.92,
) -> bool:
    """Return True if the hand is already over the target basket slot at `release_timeout`."""
    hand, rot = dm.franka_hand_fk(np.asarray(q, dtype=np.float64)[:7])
    tip = hand + dm.TIP_M * rot[:, 2]
    xy_dist = float(np.hypot(tip[0] - slot_xy[0], tip[1] - slot_xy[1]))
    return bool(xy_dist <= max_xy_m and float(tip[2]) <= max_tip_z_m)


def post_release_basket_check(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    slot: str,
    level: int,
) -> dict:
    """Pure-RGB post-release diagnostic measuring visual change inside the destination slot."""
    color = slot.split("/")[1]
    cup = color in ("orange", "white")
    rad = 0.036 if cup else 0.060
    z_mid = L.BASKET_FLOOR_Z + ((0.055 if cup else 0.030) + int(level) * L.BOWL_STACK_STEP)
    sx, sy = SLOTS[slot]
    pts = np.column_stack(
        [
            sx + rad * np.cos(_ANGLES32),
            sy + rad * np.sin(_ANGLES32),
            np.full(len(_ANGLES32), z_mid, dtype=np.float64),
        ]
    )
    try:
        uv = np.rint(dm.project_45(pts)).astype(np.int32)
    except ValueError:
        return dict(slot=slot, ok=False, reason="out_of_view")
    h, w = after_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [uv], 1)
    m = mask > 0
    if int(m.sum()) < 15:
        return dict(slot=slot, ok=False, reason="tiny_roi")
    diff = np.abs(after_rgb[m].astype(np.int16) - before_rgb[m].astype(np.int16)).max(axis=1)
    changed_frac = float((diff >= 20).mean())
    return dict(slot=slot, changed_frac=round(changed_frac, 3), observed_change=bool(changed_frac >= 0.25))
