"""CPU association of Color16 candidate masks from one RGB camera."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import combinations, product
from math import hypot, isfinite
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from color16.controller import Cue

COLORS = ("black", "gray", "orange", "white")
MAX_PER_COLOR = 4


@dataclass(frozen=True, eq=False)
class Candidate:
    color: str
    mask: np.ndarray


@dataclass(frozen=True, eq=False)
class Observation:
    uid: str
    color: str
    x: float
    y: float
    mask: np.ndarray


@dataclass(frozen=True, eq=False)
class _Detection:
    candidate: Candidate
    x: float
    y: float
    area: int
    bounds: tuple[int, int, int, int]

    def covers(self, x: float, y: float) -> bool:
        left, top, right, bottom = self.bounds
        return left <= x < right and top <= y < bottom

    def overlaps(self, other: _Detection) -> bool:
        left, top, right, bottom = self.bounds
        other_left, other_top, other_right, other_bottom = other.bounds
        left, top = max(left, other_left), max(top, other_top)
        right, bottom = min(right, other_right), min(bottom, other_bottom)
        if left >= right or top >= bottom:
            return False
        window = np.s_[top:bottom, left:right]
        return bool(np.any(self.candidate.mask[window] & other.candidate.mask[window]))


@dataclass(frozen=True)
class _Anchor:
    color: str
    x: float
    y: float
    area: int
    frame: int


def _unambiguous_matches(
    distances: list[dict[int, float]], margin: float
) -> dict[int, int]:
    """Keep edges shared by every maximum-cardinality assignment within the margin."""
    best_count = -1
    assignments = []
    for choices in product(*[(None, *row) for row in distances]):
        matched = [j for j in choices if j is not None]
        count = len(matched)
        if count < best_count or len(set(matched)) != count:
            continue
        if count > best_count:
            assignments.clear()
            best_count = count
        cost = sum(distances[i][j] for i, j in enumerate(choices) if j is not None)
        assignments.append((cost, choices))

    limit = min(cost for cost, _ in assignments) + margin
    near_best = [choices for cost, choices in assignments if cost <= limit]
    return {
        i: j
        for i, j in enumerate(near_best[0])
        if j is not None and all(choices[i] == j for choices in near_best)
    }


class RGBTracker:
    """Keep one tracker per episode and call update once for every camera frame.

    Masks must represent individual RGB candidates. Positions and thresholds use
    camera pixels. An empty update records a frame with no usable candidates.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        *,
        max_step_px: float = 10,
        ambiguity_px: float = 3,
        max_missed: int = 2,
    ) -> None:
        if len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("shape must contain positive integer (height, width)")
        if not isfinite(max_step_px) or max_step_px <= 0:
            raise ValueError("max_step_px must be positive and finite")
        if not isfinite(ambiguity_px) or ambiguity_px < 0:
            raise ValueError("ambiguity_px must be nonnegative and finite")
        if type(max_missed) is not int or max_missed < 0:
            raise ValueError("max_missed must be a nonnegative integer")
        self.shape = tuple(shape)
        self.max_step_px = max_step_px
        self.ambiguity_px = ambiguity_px
        self.max_missed = max_missed
        self._frame = 0
        self._next_uid = 1
        self._tracks: dict[str, _Anchor] = {}

    def _detect(self, candidate: Candidate) -> _Detection:
        if candidate.color not in COLORS:
            raise ValueError(f"unsupported Color16 color {candidate.color!r}")
        mask = candidate.mask
        if (
            not isinstance(mask, np.ndarray)
            or mask.dtype != np.bool_
            or mask.shape != self.shape
        ):
            raise ValueError(f"candidate mask must be bool with shape {self.shape}")
        ys, xs = np.nonzero(mask)
        if not len(xs):
            raise ValueError("candidate mask must not be empty")
        bounds = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        return _Detection(candidate, float(xs.mean()), float(ys.mean()), len(xs), bounds)

    def _record(self, uid: str, detection: _Detection) -> Observation:
        color, x, y = detection.candidate.color, detection.x, detection.y
        self._tracks[uid] = _Anchor(color, x, y, detection.area, self._frame)
        mask = detection.candidate.mask.copy()
        mask.setflags(write=False)
        return Observation(uid, color, x, y, mask)

    def update(self, candidates: Iterable[Candidate]) -> dict[str, Observation]:
        """Return current masks for clear associations and keep missing anchors briefly."""
        detections = sorted(
            (self._detect(candidate) for candidate in candidates),
            key=lambda d: (d.candidate.color, d.x, d.y),
        )
        self._frame += 1
        self._tracks = {
            uid: anchor
            for uid, anchor in self._tracks.items()
            if self._frame - anchor.frame <= self.max_missed + 1
        }
        blocked = set()
        for a, b in combinations(detections, 2):
            same_color = a.candidate.color == b.candidate.color
            close = same_color and hypot(a.x - b.x, a.y - b.y) <= self.ambiguity_px
            if close or a.overlaps(b):
                blocked.update((a, b))

        visible = {}
        for color in COLORS:
            group = [d for d in detections if d.candidate.color == color]
            if not group or len(group) > MAX_PER_COLOR:
                continue
            tracks = [(uid, a) for uid, a in self._tracks.items() if a.color == color]
            distances = []
            for _, anchor in tracks:
                gate = self.max_step_px * (self._frame - anchor.frame)
                costs = [hypot(d.x - anchor.x, d.y - anchor.y) for d in group]
                distances.append({j: cost for j, cost in enumerate(costs) if cost <= gate})

            for j, detection in enumerate(group):
                covered = sum(
                    j in distances[i] and detection.covers(anchor.x, anchor.y)
                    for i, (_, anchor) in enumerate(tracks)
                )
                if covered > 1:
                    blocked.add(detection)

            for i, j in _unambiguous_matches(distances, self.ambiguity_px).items():
                uid, anchor = tracks[i]
                detection = group[j]
                # A large area change can indicate a partial or merged candidate.
                if detection not in blocked and 0.65 <= detection.area / anchor.area <= 1.5:
                    visible[uid] = self._record(uid, detection)

            possible = {j for row in distances for j in row}
            capacity = MAX_PER_COLOR - len(tracks)
            new = [d for j, d in enumerate(group) if j not in possible and d not in blocked]
            if len(new) <= capacity:
                for detection in new:
                    uid = f"rgb/{self._next_uid}"
                    self._next_uid += 1
                    visible[uid] = self._record(uid, detection)
        return visible


def masks_for_cue(
    cue: Cue,
    visible: Mapping[str, Observation],
    slots: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Supply controller.frame with its target, or signal that the caller must wait."""
    if cue.target == cue.slot:
        return {cue.target: slots[cue.target]} if slots is not None and cue.target in slots else {}
    observation = visible.get(cue.target)
    return {cue.target: observation.mask} if observation is not None else {}
