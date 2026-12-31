"""Causal 2D support-rim localization for the fixed V1 RGB camera."""

from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace
import cv2
import numpy as np
from hybrid.vision import Reobserve
from tuning.cues import target, OnlineGuide
from render44 import render as original, slot_mask, INK, PINK, WHITE, AA, pixel

VERSION = "adv45-v1-visual-stack-v1"
STACK = "Stack the bowl."


@lru_cache(None)
def stencil(slot, level):
    if slot not in ("slot/gray/0", "slot/black/0") or level not in (1, 2, 3):
        raise Reobserve("invalid support")
    center, rim = target(SimpleNamespace(slot=slot, level=level - 1))
    x, y = np.rint(center).astype(int)
    # The top and sides of the projected lip are visible against the basket.
    # The lower arc touches the body of the bowl and is not a silhouette.
    # Center the arc at the uppermost samples.
    mid = np.flatnonzero(rim[:, 1] == rim[:, 1].min())
    sides = (np.arange(-25, 26) + round(np.median(mid))) % len(rim)
    pts = rim[sides].astype(float) - [x - 48, y - 44] - 0.5
    v = rim[sides] - center
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    shifts = np.mgrid[-8:9, -11:12][::-1].reshape(2, -1).T.copy()

    def at(d):
        a = np.rint(pts + d * v).astype(int)[None] + shifts[:, None]
        return a[..., 1] * 96 + a[..., 0]

    return x, y, shifts, at(-2), at(2), at(-5), at(-1), at(1)


def detect(crop, slot, level, detail=False):
    _, _, shifts, inner, outer, body, a, b = stencil(slot, level)
    rgb = crop.reshape(-1, 3).astype(np.int16)
    red, green, blue = rgb.T
    basket = (green > red + 18) & (green > blue + 8)
    tone = (~basket) & (red < 145 if slot == "slot/black/0" else red > 91)
    diff = np.abs(rgb[inner] - rgb[outer]).max(axis=2)
    edge = (
        np.minimum(diff / (38 if slot == "slot/black/0" else 55), 1.0)
        + 0.25 * basket[outer]
    ) * tone[inner]
    edge += (
        0.45 * np.minimum(np.abs(rgb[a] - rgb[b]).max(axis=2) / 100, 1) * tone[inner]
    )
    groups = np.stack([e.mean(1) for e in np.array_split(edge, 5, axis=1)], 1)
    score = groups.mean(1) + 0.24 * groups.min(1) + 0.14 * tone[body].mean(1)
    best = int(score.argmax())
    dx, dy = shifts[best]
    ok = (
        score[best] > 1.02
        and groups[best].min() > 0.40
        and tone[body[best]].mean() > 0.78
        and abs(dx) < 11
        and abs(dy) < 8
    )
    if detail:
        return ok, (dx, dy), round(score[best], 2), np.round(groups[best], 2)
    return (int(dx), int(dy)) if ok else None


class Support:
    """One pick + place. Keep the measured displacement through gripper occlusion."""

    def __init__(self):
        self.key = None
        self.tick = None
        self.candidates = []
        self.offset = None
        self.lock_tick = None
        self.stack_tick = None
        self.start = None

    def observe(self, tick, front, cue):
        if front.dtype != np.uint8 or front.shape != (480, 640, 3):
            raise Reobserve("expected untouched front RGB")
        if self.tick is not None and tick != self.tick + 1:
            raise Reobserve("missing or stale RGB")
        self.tick = tick
        key = (cue.uid, cue.slot, cue.level)
        if self.key is None:
            if not cue.text.startswith("Pick "):
                raise Reobserve("missing pick context")
            self.key = key
            self.start = tick
        if key != self.key:
            raise Reobserve("changed transfer")
        if not cue.level:
            if cue.text == STACK:
                raise Reobserve("no support")
            return
        if cue.text not in ("Pick the bowl.", STACK) or (
            self.stack_tick is not None and cue.text != STACK
        ):
            raise Reobserve("incorrect stack command")
        if cue.text == STACK and self.stack_tick is None:
            self.stack_tick = tick
        if self.offset is not None or (
            self.stack_tick is not None and tick - self.stack_tick >= 32
        ):
            return
        if (tick - self.start) % (2 if tick - self.start < 10 else 3):
            return
        x, y, *_ = stencil(cue.slot, cue.level)
        hit = detect(front[y - 44 : y + 44, x - 48 : x + 48], cue.slot, cue.level)
        if hit is None:
            return
        self.candidates.append(hit)
        self.candidates = self.candidates[-5:]
        votes = np.asarray(self.candidates)
        near = votes[np.max(abs(votes - hit), axis=1) <= 1]
        if len(near) >= 3:
            self.offset = tuple(np.rint(np.median(near, axis=0)).astype(int).tolist())
            self.lock_tick = tick

    def paint(self, front, g):
        self.observe(g.tick, front, g.cue)
        if g.cue.text != STACK:
            if not g.cue.text.startswith("Pick"):
                g = replace(g, mask=slot_mask(g.cue))
            return g, original(front, g)
        OnlineGuide.from_current(g).render(front, g.tick, g.cue)
        center, rim = target(g.cue)
        d = np.asarray(self.offset or (0, 0), dtype=np.int32)
        center, rim = center + d, rim + d
        out = front.copy()
        for color, width in ((INK, 8), (PINK, 4)):
            for k in range(0, 96, 24):
                arc = rim[np.arange(k - 7, k + 8) % 96]
                cv2.polylines(out, [arc], False, color, width, AA)
        for radius, color in ((7, INK), (5, WHITE), (3, PINK)):
            cv2.circle(out, pixel(center), radius, color, -1, AA)
        mask = np.zeros(front.shape[:2], np.uint8)
        cv2.fillPoly(mask, [rim], 1)
        return replace(g, mask=mask.view(bool)), out
