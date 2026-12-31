"""Conservative CPU candidates from RGB and a camera-calibrated source region."""

from itertools import combinations

import cv2
import numpy as np

from color16.tracker import Candidate

_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def _single_body(mask: np.ndarray, area: int) -> bool:
    # Separate substantial cores indicate joined silhouettes.
    padded = np.pad(mask.astype(np.uint8), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_3)
    core = (distance >= 0.60 * distance.max()).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(core)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if np.count_nonzero(areas >= max(4, 0.25 * areas.max())) > 1:
        return False

    contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    return (
        area / mask.size >= 0.45
        and hull_area > 0
        and cv2.contourArea(contour) >= 0.78 * hull_area
    )


def _classify(family: str, h: np.ndarray, s: np.ndarray, v: np.ndarray) -> str | None:
    # OpenCV HSV uses H in [0, 179] and S and V in [0, 255].
    if family == "orange":
        confident = (7 <= h) & (h <= 22) & (s >= 110) & (v >= 120)
        return "orange" if confident.mean() >= 0.70 else None
    if family == "white":
        confident = (s <= 22) & (v >= 191)
        return "white" if confident.mean() >= 0.70 else None

    black = (v <= 76).mean()
    gray = (v >= 94).mean()
    if black >= 0.70 and gray <= 0.20:
        return "black"
    if gray >= 0.55 and black <= 0.23 and gray - black >= 0.30:
        return "gray"
    return None


class RGBSegmenter:
    """Segment one fixed RGB camera with a source ROI drawn at its native resolution.

    The source ROI should cover possible object silhouettes and exclude the robot
    and destination bins as far as the camera projection allows. Area limits are
    calibrated in pixels for this resolution. Only confident foreground pixels
    are returned, so strong highlights can leave holes in a candidate.
    """

    def __init__(self, roi: np.ndarray, *, min_area_px: int, max_area_px: int) -> None:
        if not isinstance(roi, np.ndarray) or roi.dtype != np.bool_ or roi.ndim != 2:
            raise ValueError("source ROI must be a two-dimensional bool array")
        if not roi.any() or roi.all():
            raise ValueError("source ROI must be a nonempty proper subset of the image")
        if (
            type(min_area_px) is not int
            or type(max_area_px) is not int
            or not 0 < min_area_px <= max_area_px
        ):
            raise ValueError("expected positive integer area limits in pixels")

        yy, xx = np.nonzero(roi)
        self._shape = roi.shape
        self._window = np.s_[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
        self._roi = roi[self._window].copy()
        interior = cv2.erode(
            self._roi.astype(np.uint8), _KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0
        ).astype(bool)
        if not interior.any():
            raise ValueError("source ROI has no interior pixels")
        self._edge = self._roi & ~interior
        self._min_area = min_area_px
        self._max_area = max_area_px

    def segment(self, rgb: np.ndarray) -> list[Candidate]:
        """Return only clear, single-body candidates as full-frame bool masks."""
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.shape != (*self._shape, 3)
        ):
            raise ValueError(f"expected uint8 RGB frame of shape {(*self._shape, 3)}")

        h, s, v = cv2.split(cv2.cvtColor(rgb[self._window], cv2.COLOR_RGB2HSV))
        supports = (
            ("bowl", (s <= 46) & (v <= 150)),
            ("orange", (4 <= h) & (h <= 27) & (s >= 86) & (v >= 95)),
            ("white", (s <= 26) & (v >= 180)),
        )
        found = []
        for family, support in supports:
            mask = (support & self._roi).astype(np.uint8)
            closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _KERNEL)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(closed & self._roi)
            min_ratio, max_ratio = (0.30, 0.88) if family == "bowl" else (0.80, 2.35)
            for i in range(1, count):
                x, y, w, height, area = map(int, stats[i])
                if not self._min_area <= area <= self._max_area:
                    continue
                if not min_ratio < height / w <= max_ratio:
                    continue
                window = np.s_[y : y + height, x : x + w]
                body = labels[window] == i
                if np.any(body & self._edge[window]) or not _single_body(body, area):
                    continue
                color = _classify(family, h[window][body], s[window][body], v[window][body])
                if color is not None:
                    component = np.zeros_like(self._roi)
                    component[window] = body
                    found.append((color, component))

        blocked = set()
        for (i, (_, a)), (j, (_, b)) in combinations(enumerate(found), 2):
            if np.any(cv2.dilate(a.astype(np.uint8), _KERNEL) & b):
                blocked.update((i, j))

        candidates = []
        for i, (color, component) in enumerate(found):
            if i not in blocked:
                mask = np.zeros(self._shape, dtype=bool)
                mask[self._window] = component
                candidates.append(Candidate(color, mask))
        return candidates
