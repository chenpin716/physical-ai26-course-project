"""Detect exposed stack tops from RGB rim geometry without assigning a color."""

from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class _Rim:
    left: int
    right: int
    top: int
    seam: int
    score: float

    @property
    def width(self) -> int:
        return self.right - self.left


def _rise_proposals(
    dy: np.ndarray, threshold: np.ndarray, roi: np.ndarray, frame_width: int
) -> Iterator[tuple[int, int, int]]:
    strong = (dy >= threshold).astype(np.float32)
    strength = np.clip(dy / threshold, 0, 3)
    for fraction in (0.014, 0.020, 0.026):
        tile = max(3, round(fraction * frame_width))
        coverage = cv2.boxFilter(strong, -1, (tile, 1))
        coherent = (
            (coverage >= 0.60)
            & (np.roll(coverage, tile, axis=1) >= 0.60)
            & (np.roll(coverage, -tile, axis=1) >= 0.60)
        )
        coherent[:, : 2 * tile] = False
        coherent[:, -2 * tile :] = False
        response = cv2.boxFilter(strength, -1, (3 * tile, 1)) * (coherent & roi)
        neighborhood = np.ones((5, 2 * tile + 1), dtype=np.uint8)
        maxima = (response >= 1.10) & (response == cv2.dilate(response, neighborhood))
        _, labels, stats, centers = cv2.connectedComponentsWithStats(maxima.astype(np.uint8))
        for i, (left, top, width, height, _) in enumerate(stats[1:], 1):
            rows, cols = np.nonzero(labels[top : top + height, left : left + width] == i)
            x, y = centers[i]
            best = np.argmin((cols + left - x) ** 2 + (rows + top - y) ** 2)
            yield int(rows[best] + top), int(cols[best] + left), 5 * tile


def _side_peaks(
    strength: np.ndarray, luma: np.ndarray, start: int, stop: int, direction: int
) -> list[int]:
    candidates = [
        x
        for x in range(max(1, start), min(len(strength) - 1, stop))
        if strength[x] >= max(9, strength[x - 1], strength[x + 1])
        and direction * luma[x] >= 0.12 * strength[x]
    ]
    return sorted(candidates, key=lambda x: strength[x], reverse=True)[:2]


def _sides(
    side_strength: np.ndarray, dx_luma: np.ndarray, rise: int, x: int, width: int
) -> Iterator[tuple[int, int, float]]:
    upper, lower = rise - round(0.35 * width), rise - round(0.12 * width)
    left_start, left_stop = x - round(0.76 * width), x - round(0.26 * width)
    right_start, right_stop = x + round(0.26 * width), x + round(0.76 * width)
    if upper < 0 or lower <= upper or left_start < 0 or right_stop >= side_strength.shape[1]:
        return

    band = side_strength[upper:lower]
    luma = dx_luma[upper:lower].mean(axis=0)
    strength = band.mean(axis=0)
    lefts = _side_peaks(strength, luma, left_start, left_stop, -1)
    rights = _side_peaks(strength, luma, right_start, right_stop, 1)
    tolerance = max(2, round(0.085 * width))
    halves = [half.mean(axis=0) for half in np.array_split(band, 2, axis=0)]
    for left in lefts:
        for right in rights:
            if not 0.72 * width <= right - left <= 1.30 * width:
                continue
            # Both sides must persist through the upper and lower halves of the cap.
            if all(
                response[max(0, edge - tolerance) : edge + tolerance + 1].max() >= 7
                for edge in (left, right)
                for response in halves
            ):
                yield left, right, float(min(strength[left], strength[right]))


def _row_strength(signed: np.ndarray, threshold: np.ndarray, direction: int) -> np.ndarray:
    contrast = direction * signed
    tiles = np.array_split(contrast >= threshold, 3, axis=1)
    coherent = np.logical_and.reduce([tile.mean(axis=1) >= 0.58 for tile in tiles])
    return np.median(contrast, axis=1) * coherent


def _peak(response: np.ndarray, center: int, low: float, high: float) -> int | None:
    start = max(0, center + round(low))
    stop = min(len(response), center + round(high) + 1)
    if start >= stop:
        return None
    row = start + int(np.argmax(response[start:stop]))
    return row if response[row] > 0 else None


def _rim(
    dy: np.ndarray,
    threshold: np.ndarray,
    roi: np.ndarray,
    chroma: np.ndarray,
    rise: int,
    left: int,
    right: int,
    side_score: float,
) -> _Rim | None:
    width = right - left
    inset = round(0.15 * width)
    columns = slice(left + inset, right - inset + 1)
    if rise < 0.54 * width or rise + 0.27 * width >= dy.shape[0]:
        return None
    positive = _row_strength(dy[:, columns], threshold[:, columns], 1)
    negative = _row_strength(dy[:, columns], threshold[:, columns], -1)
    rise = _peak(positive, rise, -0.045 * width, 0.045 * width)
    if rise is None:
        return None
    seam = _peak(negative, rise, -0.15 * width, -0.055 * width)
    top = _peak(negative, rise, -0.53 * width, -0.34 * width)
    lower_wall = _peak(negative, rise, 0.095 * width, 0.255 * width)
    if seam is None or top is None or lower_wall is None:
        return None
    lip = _peak(negative, top, 0.095 * width, 0.25 * width)
    if (
        lip is None
        or not 0.105 * width <= seam - lip <= 0.245 * width
        or not 0.25 * width <= seam - top <= 0.43 * width
    ):
        return None

    if not roi[top - 1 : lower_wall + 2, left : right + 1].all():
        return None
    # Check each face locally. The exposed areas can have different chromaticity.
    for face in (chroma[lip:seam, columns], chroma[rise:lower_wall, columns]):
        center = np.median(face, axis=(0, 1))
        if np.percentile(np.linalg.norm(face - center, axis=2), 85) > 0.09:
            return None
    score = min(positive[rise], negative[seam], negative[lower_wall]) + negative[top] + side_score
    return _Rim(left, right, top, seam, float(score))


def _mask(rim: _Rim, luma: np.ndarray, chroma: np.ndarray) -> np.ndarray | None:
    start, stop = rim.top + 1, rim.seam
    rows = np.arange(start, stop)
    cols = np.arange(rim.left, rim.right + 1)
    phase = (rows - start) / max(1, stop - start - 1)
    inset = rim.width * (0.07 + 0.12 * (2 * phase - 1) ** 4)
    envelope = (
        (cols >= rim.left + inset[:, None]) & (cols <= rim.right - inset[:, None])
    )
    window = np.s_[start:stop, rim.left : rim.right + 1]
    light = luma[window]
    colors = chroma[window]
    middle = slice(round(0.29 * rim.width), round(0.71 * rim.width))
    light_center = np.median(light[:, middle], axis=1, keepdims=True)
    color_center = np.median(colors[:, middle], axis=1, keepdims=True)
    supported = envelope & (
        (np.abs(light - light_center) <= np.maximum(22, 0.18 * light_center))
        & (np.linalg.norm(colors - color_center, axis=2) <= 0.07)
    )
    if supported.sum() < 0.88 * envelope.sum():
        return None
    result = np.zeros(luma.shape, dtype=bool)
    result[window] = supported
    return result


def _same_column(rim: _Rim, other: _Rim) -> bool:
    intersection = min(rim.right, other.right) - max(rim.left, other.left)
    return intersection >= 0.55 * min(rim.width, other.width)


def detect(rgb: np.ndarray, roi: np.ndarray) -> list[np.ndarray]:
    """Return visible top-bowl masks using only a uint8 RGB frame and bool source ROI."""
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
    ):
        raise ValueError("expected an HWC uint8 RGB frame")
    if (
        not isinstance(roi, np.ndarray)
        or roi.dtype != np.bool_
        or roi.shape != rgb.shape[:2]
        or not roi.any()
        or roi.all()
    ):
        raise ValueError("expected a nonempty, calibrated bool ROI matching the RGB frame")

    ys, xs = np.nonzero(roi)
    window = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    source = rgb[window]
    local_roi = roi[window]
    frame_width = rgb.shape[1]
    lab = cv2.cvtColor(source, cv2.COLOR_RGB2LAB).astype(np.float32)
    smooth = cv2.GaussianBlur(lab, (5, 5), 1)
    rgb_float = source.astype(np.float32)
    chroma = rgb_float / np.maximum(1, rgb_float.sum(axis=2, keepdims=True))
    luma = smooth[:, :, 0]
    dy = np.zeros_like(luma)
    dy[1:-1] = luma[2:] - luma[:-2]
    dx = np.zeros_like(smooth)
    dx[:, 1:-1] = smooth[:, 2:] - smooth[:, :-2]
    side_strength = np.sqrt(dx[:, :, 0] ** 2 + 1.45 * np.sum(dx[:, :, 1:] ** 2, axis=2))
    threshold = np.maximum(4.5, 0.040 * luma)

    candidates = []
    for rise, x, width in _rise_proposals(dy, threshold, local_roi, frame_width):
        for left, right, strength in _sides(side_strength, dx[:, :, 0], rise, x, width):
            rim = _rim(dy, threshold, local_roi, chroma, rise, left, right, strength)
            if rim is not None:
                candidates.append(rim)

    masks = []
    distinct = []
    for rim in sorted(candidates, key=lambda c: (-c.score, c.top)):
        if any(
            _same_column(rim, other) and abs(rim.top - other.top) < 0.12 * rim.width
            for other, _ in distinct
        ):
            continue
        mask = _mask(rim, luma, chroma)
        if mask is not None:
            distinct.append((rim, mask))

    kept = []
    for rim, mask in sorted(distinct, key=lambda item: item[0].top):
        if any(
            _same_column(rim, other) and rim.top - other.top <= 0.80 * other.width
            for other in kept
        ):
            continue
        full = np.zeros(roi.shape, dtype=bool)
        full[window] = mask
        masks.append(full)
        kept.append(rim)
    return masks
