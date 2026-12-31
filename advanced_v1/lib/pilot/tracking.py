"""Causal Adv45 target guides. Only RGB, SAM proposal and current task decisions."""

from dataclasses import dataclass
import cv2
import numpy as np
from camera import ADV45
from camera.adv45 import VIEW, destination_mask, _slot_projection
from color16.controller import Cue, KINDS
from color16.layout import L
from hybrid.vision import Guide, NORMAL, SHAPE, Reobserve


@dataclass(frozen=True)
class Selection:
    color: str
    slot: str
    mask: np.ndarray


def geometry(mask, cup):
    # Recover the mouth from upper chords; the cup handle hangs below them.
    x, y, w, h = cv2.boundingRect(mask.view("u1"))
    if not (
        24 <= w <= 55 and 32 <= h <= 75 if cup else 43 <= w <= 83 and 30 <= h <= 95
    ):
        raise Reobserve(f"ambiguous SAM region {w}x{h}")
    radius = 0.033 if cup else 0.057
    z = L.TABLE_Z + (0.097 if cup else 0.105)
    center = np.array(
        [x + (w - 1) / 2, y + (0.34 if cup else 0.35) * (0.90 * w if cup else w)]
    )
    for _ in range(2):
        xyz = VIEW.inverse(center, z)[0]
        offsets = (
            VIEW.project(xyz + np.column_stack((NORMAL * radius, np.zeros(24))))
            - center
        )
        dy = -offsets[:, 1].min()
        a = mask[y + round(0.5 * dy) : y + round(1.1 * dy), x : x + w]
        valid = a.any(1)
        if not valid.any():
            raise Reobserve("no mouth chords")
        mids = (a.argmax(1) + w - 1 - a[:, ::-1].argmax(1)) / 2
        center = np.array([x + np.median(mids[valid]), y + dy])
    uv = np.rint(center + 0.82 * offsets).astype(int)
    arcs = tuple(np.flatnonzero(mask[uv[:, 1], uv[:, 0]]).tolist())
    return center, offsets, arcs


def flow(prev, now, center):
    # Use corners close to the mouth including the gripping fingers. Reject
    # flow crossing occlusion boundaries with a forward/backward check.
    x, y = np.rint(center).astype(int)
    a, b = max(y - 43, 0), max(x - 33, 0)
    area = prev[a : y + 30, b : x + 34]
    p = cv2.goodFeaturesToTrack(area, 64, 0.004, 4)
    if p is None:
        raise Reobserve("missing lift features")
    p += np.array([b, a], np.float32)
    opts = dict(winSize=(15, 15), maxLevel=2)
    q, f, _ = cv2.calcOpticalFlowPyrLK(prev, now, p, None, **opts)
    r, g, _ = cv2.calcOpticalFlowPyrLK(now, prev, q, None, **opts)
    ok = ((f & g).ravel() > 0) & (np.linalg.norm((p - r)[:, 0], axis=1) < 1.0)
    d = (q - p)[ok, 0]
    if len(d) < 3:
        raise Reobserve("unreliable lift flow")
    move = np.median(d, axis=0)
    if np.linalg.norm(move) > 15:
        raise Reobserve("implausible lift motion")
    return move


class FrameTracker:
    def __init__(self, *, axis_width=3):
        self.axis_width = axis_width
        self.tick = self.revision = self.phase = -1
        self.placed = {}

    def start(self, revision, front, selection):
        s = selection
        if (
            s.mask.dtype != bool
            or s.mask.shape != SHAPE
            or s.slot.split("/")[1] != s.color
        ):
            raise Reobserve("SAM identity")
        self.color = s.color
        self.slot = s.slot
        self.kind = KINDS[s.color]
        self.uid = f"{s.color}-t{revision:02d}"
        prior = self.placed.setdefault(s.color, [])
        self.level = len(prior) if self.kind == "bowl" else 0
        self.support = prior[-1] if self.level else s.slot
        prior.append(self.uid)
        self.center, self.offsets, self.arcs = geometry(s.mask, self.kind == "cup")
        self.shift = np.zeros(2)
        self.y, self.x = np.nonzero(s.mask)
        self.reference = front[self.y, self.x].astype(np.int16)

    def update(self, tick, front, revision, phase, choice, selection=None):
        if (
            tick != self.tick + 1
            or front.shape != (*SHAPE, 3)
            or front.dtype != np.uint8
        ):
            raise Reobserve("stale or missing frame")
        if (
            revision == self.revision + 1
            and phase == 0
            and self.phase in (-1, 7)
            and selection is not None
        ):
            self.start(revision, front, selection)
        elif (
            revision != self.revision
            or selection is not None
            or phase not in (self.phase, self.phase + 1)
            or phase > 7
        ):
            raise Reobserve("stale selection or phase")
        self.revision, self.tick, self.phase = revision, tick, phase
        if phase >= 4:
            text = "Stack the bowl." if self.level else f"Place the {self.kind}."
            cue = Cue(text, self.support, self.uid, self.slot, self.level)
            mask = destination_mask(cue)
            self.mode = "slot"
            if self.level:
                # The support is static. Only draw its visible pixels. When
                # obscured by the load, mark the calibrated landing zone.
                u, v = np.rint(
                    _slot_projection(self.color, self.slot, self.level - 1)
                ).astype(int)
                y, x = np.ogrid[-19:20, -27:28]
                roi = np.s_[v - 19 : v + 20, u - 27 : u + 28]
                r, g, b = front[roi].astype(np.int16).transpose(2, 0, 1)
                tone = (
                    (r < 87) & (r > b + 1)
                    if self.color == "black"
                    else (r >= 85) & (r < 181) & (r > b + 6) & (r - b < 40)
                )
                visible = ((x / 27) ** 2 + (y / 19) ** 2 <= 1) & tone
                if visible.sum() >= 160 and phase == 4:
                    mask = np.zeros(SHAPE, bool)
                    mask[roi] = visible
                    self.mode = "support"
                else:
                    self.mode = "landing"
            return Guide(tick, cue, mask, profile=ADV45, axis_width=self.axis_width)
        if phase >= 2:
            gray = cv2.cvtColor(front, cv2.COLOR_RGB2GRAY)
            if phase == 3:
                self.shift += flow(self.prev, gray, self.center + self.shift)
            self.prev = gray
        dx, dy = np.rint(self.shift).astype(int)
        y, x = self.y + dy, self.x + dx
        if min(y) < 0 or min(x) < 0 or max(x) >= 640 or max(y) >= 480:
            raise Reobserve("lost target")
        rgb = front[y, x].astype(np.int16)
        keep = np.max(np.abs(rgb - self.reference), axis=1) < (39 if phase == 3 else 26)
        mask = np.zeros(SHAPE, bool)
        mask[y[keep], x[keep]] = True
        self.mode = "flow" if phase == 3 else "source"
        if keep.sum() < 48:
            raise Reobserve(f"no RGB evidence at {tick}")
        cue = Cue(f"Pick the {self.kind}.", self.uid, self.uid, self.slot, self.level)
        if phase == 3:
            return Guide(tick, cue, mask, profile=ADV45, axis_width=self.axis_width)
        if choice not in self.arcs:
            raise Reobserve(f"missing chosen rim at {tick}")
        offset = self.offsets[choice]
        point = self.center + offset
        axis = point + np.array([-0.64, 0.64])[:, None] * offset
        return Guide(
            tick,
            cue,
            mask,
            self.arcs,
            tuple(point),
            tuple(map(tuple, axis)),
            choice,
            ADV45,
            axis_width=self.axis_width,
        )
