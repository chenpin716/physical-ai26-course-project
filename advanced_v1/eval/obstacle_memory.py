"""Keep unexpectedly lost RGB obstacles separate from selectable detections."""

from dataclasses import dataclass
from math import dist

import cv2
import numpy as np
from camera import mouth
from color16.closed_loop import _roi_color_fraction
from color16.layout import L
from hybrid.motion import clear, scene_boxes


@dataclass(frozen=True)
class Column:
    uid: str
    kind: str
    color: str
    est_x: float
    est_y: float
    est_level: int

    @property
    def xy(self):
        return self.est_x, self.est_y

    @property
    def est_height(self):
        return (
            0.097 if self.kind == "cup" else 0.054 + self.est_level * L.BOWL_STACK_STEP
        )

    @classmethod
    def snapshot(cls, t):
        return cls(
            str(t.uid),
            t.kind,
            t.color,
            float(t.est_x),
            float(t.est_y),
            int(t.est_level),
        )

    def covered(self, scene):
        # Reuse the native 24 mm position association. Never depend on stable IDs.
        return any(t.kind == self.kind and dist(self.xy, t.xy) < 0.024 for t in scene)


class ObstacleMemory:
    """A no-close rescan cannot certify removal. Missing columns are obstacle-only."""

    def __init__(self):
        self.previous = ()
        self.missing = ()
        self.boxes = ()

    def scan(self, targets, *, after_unclosed):
        current = tuple(Column.snapshot(t) for t in targets)
        candidates = self.missing + (self.previous if after_unclosed else ())
        self.missing = tuple(t for t in candidates if not t.covered(current))
        self.previous = current
        # Process each snapshot separately. A later frame can reuse its UID.
        self.boxes = tuple(
            box
            for t in self.missing
            for box in scene_boxes([t], {})
            if box.tag == t.uid
        )

    def corroborate(self, rgb, kind):
        """Cross-basket alarms need current rim contrast and class color at the last position.

        The projected polygon is only a search region. It never becomes a detected object,
        segmentation output, grasp, cue or policy input.
        """
        if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
            raise ValueError("expected unpainted front RGB")
        reports = []
        retained = []
        for t, box in zip(self.missing, self.boxes, strict=True):
            if t.kind == kind:
                continue
            uv = mouth.project(mouth.center(t), t.kind == "cup")
            roi = np.zeros(rgb.shape[:2], dtype=np.uint8)
            cv2.fillConvexPoly(roi, np.rint(uv).astype(np.int32), 1)
            _, edge = mouth.evidence(rgb, roi, uv)
            fraction = float(_roi_color_fraction(rgb[roi.astype(bool)], t.color))
            support = float(edge.mean())
            # Reuse native mouth.draw edge and table_checks.slot_evidence color minima.
            alarm = support >= 0.35 and fraction > 0.35
            reports.append(
                dict(
                    color=t.color,
                    level=t.est_level,
                    xy=t.xy,
                    edge=support,
                    color_fraction=fraction,
                    corroborated=alarm,
                )
            )
            if alarm:
                retained.append(box)
        return tuple(retained), reports

    def risk(self, path, *, other_than=None):
        """Extra obstacle risk on an otherwise admissible command. No authority to clear a path."""
        boxes = (
            self.boxes
            if other_than is None
            else tuple(
                box
                for t, box in zip(self.missing, self.boxes, strict=True)
                if t.kind != other_than
            )
        )
        return bool(boxes) and not clear(path, boxes)


def conflict(q, command, boxes):
    """Only an additional veto. Existing joint/self/table checks stay in force."""
    return bool(boxes) and not clear(np.stack([q[:7], command[:7]]), boxes)
