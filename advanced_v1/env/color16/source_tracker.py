"""Color16 source candidates and confirmed-pick identity lifecycle."""

from collections.abc import Mapping
from itertools import combinations
from math import isfinite

import cv2
import numpy as np

from color16.rim import detect
from color16.segment import RGBSegmenter
from color16.tracker import COLORS, Candidate, Observation, RGBTracker

BOWL_COLORS = ("black", "gray")
CUP_COLORS = ("orange", "white")


def _lab(rgb: np.ndarray) -> np.ndarray:
    unit_rgb = rgb.reshape(-1, 1, 3).astype(np.float32) / 255
    return cv2.cvtColor(unit_rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3)


class ColorCalibration:
    """Known-color RGB samples captured with the same camera and lighting.

    Both possible colors for the object's geometry must have references. A
    supermajority of candidate pixels must be close to one reference color and
    separated from the competing color by the requested Lab distance margin.
    """

    def __init__(
        self,
        swatches: Mapping[str, np.ndarray],
        *,
        max_delta: float = 10,
        min_margin: float = 4,
        min_support: float = 0.70,
    ) -> None:
        ranges = (
            isfinite(max_delta) and max_delta > 0,
            isfinite(min_margin) and min_margin > 0,
            isfinite(min_support) and 0.5 < min_support <= 1,
        )
        if not all(ranges):
            raise ValueError("expected positive finite color distances and support above 0.5")
        self._max_delta = max_delta
        self._min_margin = min_margin
        self._min_support = min_support
        self._references = {}
        for color, samples in swatches.items():
            rgb = np.atleast_2d(samples)
            if color not in COLORS:
                raise ValueError(f"unsupported Color16 color {color!r}")
            if rgb.ndim != 2 or rgb.shape[1] != 3 or not rgb.size or rgb.dtype.kind not in "iu":
                raise ValueError(f"{color} swatches must contain uint8-range RGB triples")
            if (rgb < 0).any() or (rgb > 255).any():
                raise ValueError(f"{color} swatches must contain uint8-range RGB triples")
            self._references[color] = _lab(np.unique(rgb, axis=0))

    def _classify(self, pixels: np.ndarray, family: tuple[str, str]) -> str | None:
        if any(color not in self._references for color in family):
            return None
        lab = _lab(pixels)
        distances = []
        for color in family:
            nearest = np.full(len(lab), np.inf, dtype=np.float32)
            for reference in self._references[color]:
                np.minimum(nearest, np.linalg.norm(lab - reference, axis=1), out=nearest)
            distances.append(nearest)
        for i, color in enumerate(family):
            selected = distances[i]
            alternative = distances[1 - i]
            support = (selected <= self._max_delta) & (alternative - selected >= self._min_margin)
            if support.mean() >= self._min_support:
                return color
        return None


def _bounds(mask: np.ndarray) -> tuple[int, int, int, int]:
    y, x = np.nonzero(mask)
    return int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1


def _under_stack(single: Candidate, top: np.ndarray) -> bool:
    if np.any(single.mask & top):
        return True
    if single.color not in BOWL_COLORS:
        return False
    left, upper, right, lower = _bounds(single.mask)
    stack_left, stack_upper, stack_right, stack_lower = _bounds(top)
    width = stack_right - stack_left
    lateral_overlap = min(right, stack_right) - max(left, stack_left)
    # A darker lower layer can have a disjoint segment inside the stack's projection.
    return (
        lateral_overlap >= 0.70 * min(right - left, width)
        and lower > stack_upper
        and upper < stack_lower + width
    )


class _SourceTracks(RGBTracker):
    def retire(self, uid: str) -> None:
        # Remove the association anchor and leave the base tracker's UID allocator intact.
        anchor = self._tracks.get(uid)
        if anchor is None or self._frame - anchor.frame > self.max_missed:
            raise ValueError(f"source UID is unknown, expired, or already picked: {uid!r}")
        del self._tracks[uid]


class SourceTracker:
    """Track only calibrated source observations for one episode and camera."""

    def __init__(
        self,
        roi: np.ndarray,
        *,
        min_area_px: int,
        max_area_px: int,
        calibration: ColorCalibration | None = None,
        max_step_px: float = 10,
        ambiguity_px: float = 3,
        max_missed: int = 2,
    ) -> None:
        self._segmenter = RGBSegmenter(roi, min_area_px=min_area_px, max_area_px=max_area_px)
        self._roi = roi.copy()
        self._calibration = calibration
        self._tracker = _SourceTracks(
            roi.shape, max_step_px=max_step_px, ambiguity_px=ambiguity_px, max_missed=max_missed
        )
        self._visible: dict[str, Observation] = {}

    @property
    def visible(self) -> dict[str, Observation]:
        return self._visible.copy()

    def update(self, rgb: np.ndarray) -> dict[str, Observation]:
        singles = self._segmenter.segment(rgb)
        candidates = []
        if self._calibration is not None:
            tops = detect(rgb, self._roi)
            conflicted = {
                index
                for (i, first), (j, second) in combinations(enumerate(tops), 2)
                if np.any(first & second)
                for index in (i, j)
            }
            geometries = [
                (mask, BOWL_COLORS) for i, mask in enumerate(tops) if i not in conflicted
            ]
            geometries.extend(
                (single.mask, BOWL_COLORS if single.color in BOWL_COLORS else CUP_COLORS)
                for single in singles
                if not any(_under_stack(single, top) for top in tops)
            )
            for mask, family in geometries:
                color = self._calibration._classify(rgb[mask], family)
                if color is not None:
                    candidates.append(Candidate(color, mask))

        self._visible = self._tracker.update(candidates)
        return self.visible

    def confirm_pick(self, uid: str) -> None:
        """Retire a caller-confirmed, live source UID, including a brief occlusion."""
        if not isinstance(uid, str) or not uid:
            raise ValueError("expected a nonempty source UID")
        self._tracker.retire(uid)
        self._visible.pop(uid, None)
