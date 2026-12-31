"""Per-contact state. No labels, object transforms or command queues cross a handoff."""

import numpy as np
from camera.adv45 import VIEW
from hybrid.control import GRIP
from hybrid.vision import Reobserve
from hybrid.motion import fk


def tcp(q, offset):
    p, r, _ = fk(q[:7])
    return p[0, -1] + offset * r[0, :, 2]


def lift_ok(projected, observed, pixels, original, gain, width):
    if not np.isfinite([*projected, *observed, pixels, original, gain, width]).all():
        return False
    return bool(
        gain >= 0.04
        and GRIP.grip_empty_min_m < width < 0.012
        and original > 0
        and pixels >= max(96, 0.075 * original)
        and observed[1] <= -9
        and np.linalg.norm(observed) >= 10
        and np.linalg.norm(observed - projected) <= 15
        and observed @ projected > 0
    )


class Pinch:
    def __init__(self, q, offset, mask):
        self.offset = offset
        self.start = tcp(q, offset)
        self.width = float(q[7:].sum())
        self.pixels = int(mask.sum())
        self.last = -1

    def guard(self, q):
        width = float(q[7:].sum())
        if not GRIP.grip_empty_min_m < width < 0.012 or abs(width - self.width) > 0.006:
            raise Reobserve("unconfirmed or slipping grip")

    def evidence(self, q, guide, shift):
        if guide.tick <= self.last or not guide.cue.text.startswith("Pick"):
            raise Reobserve("out of order lift")
        self.last = guide.tick
        self.guard(q)
        tip = tcp(q, self.offset)
        projected = np.diff(VIEW.project(np.stack((self.start, tip))), axis=0)[0]
        return lift_ok(
            projected,
            shift,
            guide.mask.sum(),
            self.pixels,
            tip[2] - self.start[2],
            q[7:].sum(),
        )


class Filter:
    """Fuse same-tick estimates only. Gripper edges require support from the fresh prediction."""

    def __init__(self, sign):
        if sign not in (-1, 1):
            raise ValueError("bad phase sign")
        self.sign = sign
        self.changed = False
        self.opposed = 0
        self.last = None
        self.previous = []

    def update(self, tick, chunk):
        if (
            chunk.shape != (3, 8)
            or not np.isfinite(chunk).all()
            or (self.last is not None and tick != self.last + 1)
        ):
            raise Reobserve("missing fresh prediction")
        self.last = tick
        action = chunk[0].copy()
        # Never blur a grasp or release across its open/close boundary.
        votes = chunk[:, 7] * self.sign
        opposite = votes[0] < -0.15 and (votes[1:] < -0.15).any()
        # Three agreeing predictions from one RGB frame can all be wrong.
        # Require a second observation, either a previous nowcast or its forecast for this tick.
        supported = bool(self.previous) and np.any(
            self.previous[0][:2, 7] * self.sign < -0.15
        )
        if self.changed:
            self.opposed = self.opposed + 1 if opposite else 0
            if self.opposed >= 2:
                raise Reobserve("persistent reversed gripper after contact")
        if not self.changed and opposite and supported:
            self.sign = -self.sign
            self.changed = True
            self.previous = []
        if self.previous:
            same = [
                p[i + 1, :7]
                for i, p in enumerate(self.previous)
                if p[i + 1, 7] * self.sign > 0
            ]
            if same:
                median = np.median([action[:7], *same], axis=0)
                action[:7] += 0.75 * np.clip(median - action[:7], -0.014, 0.014)
        action[-1] = self.sign
        self.previous = [chunk.copy(), *self.previous[:1]]
        return action
