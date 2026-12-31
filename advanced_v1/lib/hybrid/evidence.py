"""Conservative RGB and joint evidence for the simulator adapter, without object truth."""

from dataclasses import dataclass
import cv2
import numpy as np
from camera import BASE, optics
from color16.closed_loop import _roi_color_fraction
from color16.layout import SLOTS
from .control import Evidence, GRIP
from .motion import fk
from .vision import Viewed, SHAPE, Reobserve


@dataclass(frozen=True)
class Instances:
    tick: int
    tracks: dict
    profile: str = BASE


def near(tracks, point, tolerance):
    u, v = map(round, point)
    if not 0 <= u < 640 or not 0 <= v < 480:
        return []
    region = np.s_[
        max(0, v - tolerance) : v + tolerance + 1,
        max(0, u - tolerance) : u + tolerance + 1,
    ]
    return [o for o in tracks.values() if o.mask[region].any()]


def support(observed, cue, tick):
    if (
        observed.tick != tick
        or cue.text != "Stack the bowl."
        or not 1 <= cue.level <= 3
    ):
        raise Reobserve("invalid support request")
    c = cue.slot.split("/")[1]
    uv = optics(observed.profile)._slot_projection(c, cue.slot, cue.level - 1)
    hits = near(observed.tracks, uv, 4)
    if len(hits) != 1 or hits[0].color != c or hits[0].uid != cue.target:
        raise Reobserve("unverified support identity")
    return Viewed(
        cue.target,
        c,
        "bowl",
        hits[0].mask,
        *uv,
        *SLOTS[cue.slot],
        0.055,
        cue.level - 1,
        tick=tick,
        profile=observed.profile,
    )


class EvidenceBuilder:
    """Reject missing, stale or ambiguous observations. No extrapolated mask on loss."""

    def __init__(self, plan, before):
        self.plan = plan
        self.camera = optics(plan.pick.profile)
        self.before = before.copy()
        self.last = -1
        self.prev = None
        self.settled = 0
        self.grasped = False

    def observe(self, tick, q, front, instances, phase, scene=0):
        if (
            instances.tick != tick
            or instances.profile != self.plan.pick.profile
            or tick <= self.last
            or front.shape != (*SHAPE, 3)
            or front.dtype != np.uint8
        ):
            raise Reobserve("stale or invalid evidence")
        self.last = tick
        c = self.plan.place
        color = c.slot.split("/")[1]
        held = placed = None
        stable = False
        if (
            phase in ("close", "lift", "carry", "lower", "release")
            and GRIP.grip_empty_min_m < sum(q[7:]) < GRIP.grip_closed_max_m
        ):
            n, r, _ = fk(q[:7])
            p = n[0, -1] + self.plan.offset * r[0, :, 2]
            hits = near(instances.tracks, self.camera.project_point(*p), 5)
            if len(hits) == 1 and hits[0].color == color and hits[0].uid == c.uid:
                held = c.uid
                self.grasped = True
            elif hits:
                raise Reobserve("ambiguous or wrong held instance")
        if phase == "release" and self.grasped and sum(q[7:]) >= GRIP.grip_open_min_m:
            u, v = map(round, self.camera._slot_projection(color, c.slot, c.level))
            hits = near(instances.tracks, (u, v), 4)
            roi = np.s_[v - 8 : v + 9, u - 12 : u + 13]
            now = front[roi]
            changed = cv2.absdiff(now, self.before[roi]).mean() >= 5
            match = len(hits) == 1 and hits[0].uid == c.uid and hits[0].color == color
            if match and changed and _roi_color_fraction(now, color) >= 0.08:
                delta = abs(hits[0].x - u), abs(hits[0].y - v)
                # Require a newly elevated rim, not just the wall of the lower bowl.
                high_enough = (
                    not c.level
                    or abs(hits[0].y - v)
                    < abs(
                        self.camera._slot_projection(color, c.slot, c.level - 1)[1] - v
                    )
                    / 2
                )
                if max(delta) < 18 and high_enough:
                    placed = (c.uid, c.slot, c.level)
            same = self.prev is not None and cv2.absdiff(now, self.prev).mean() < 3
            self.settled = self.settled + 1 if placed and same else 0
            self.prev = now.copy()
            stable = self.settled >= 2
        return Evidence(tick, q, held, placed, stable, scene)
