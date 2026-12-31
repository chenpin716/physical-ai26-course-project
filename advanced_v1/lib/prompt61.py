"""One causal V1 cue generator. Does not issue robot actions."""

from dataclasses import replace
import numpy as np
from connected.rim import choose, selected
from hybrid.control import GRIP
from hybrid.vision import Reobserve
from pilot.tracking import FrameTracker, Selection
from refine.contact import Pinch
from render44 import render, slot_mask


def start(targets, q, tick, placed, slots):
    ep, plan, decision = choose(targets, q[:7], tick, placed, slots)
    # Freeze the RGB pick before the teacher can apply physical calibration.
    return (
        Prompt(selected(targets, plan, decision), plan.pick, placed),
        ep,
        plan,
        decision,
    )


class Prompt:
    def __init__(self, item, pick, placed):
        choice, slot = pick.choice, pick.cue.slot
        if (
            pick.cue.uid != item.uid
            or pick.tick != item.tick
            or choice not in pick.arcs
            or not np.array_equal(pick.mask, item.mask)
            or not 0 <= item.est_level < (1 if item.kind == "cup" else 8)
            or not item.pickable
            or item.color != slot.split("/")[1]
            or not 0 <= choice < 24
        ):
            raise Reobserve("unsupported source or slot")
        self.first = Selection(item.color, slot, item.mask.astype(bool, copy=True))
        self.tracker = FrameTracker()
        self.revision = sum(map(len, placed.values()))
        self.tracker.placed = {k: list(v) for k, v in placed.items()}
        self.tracker.revision = self.revision - 1
        self.tracker.phase = -1
        self.origin = pick.tick - 60
        self.tracker.tick = self.origin - 1
        self.k = choice
        cup = item.kind == "cup"
        self.offset = 0.081 if cup else 0.087
        self.point = tuple(pick.point)
        self.axis = tuple(map(tuple, pick.axis))
        self.pinch = None
        self.stable = 0
        self.ready = False
        self.opened = False

    def observe(self, tick, front, q, previous_grip):
        """Use only past command sign and current sensors, never a teacher phase."""
        tr = self.tracker
        if (
            q.shape != (9,)
            or not np.isfinite(q).all()
            or previous_grip not in (-1, 1)
            or tick != tr.tick + 1
        ):
            raise Reobserve("invalid causal observation")
        if self.ready:
            if previous_grip > 0:
                self.opened = True
            elif self.opened:
                raise Reobserve("second grasp")
            else:
                self.pinch.guard(q)
            phase = 4
        elif previous_grip < 0:
            if tr.phase < 1:
                raise Reobserve("unobserved grasp")
            width = float(q[7:].sum())
            held = GRIP.grip_empty_min_m < width < 0.012
            self.stable = self.stable + 1 if held else 0
            if (
                self.pinch is None
                and self.stable >= GRIP.confirm_frames
                and tr.phase == 2
            ):
                self.pinch = Pinch(q, self.offset, self.first.mask)
            phase = 3 if self.pinch is not None else 2
        else:
            if tr.phase >= 2:
                raise Reobserve("opened before verified lift")
            phase = 0 if tick == self.origin else 1
        g = tr.update(
            tick,
            front,
            self.revision,
            phase,
            self.k,
            self.first if tick == self.origin else None,
        )
        if phase < 3:
            g = replace(g, point=self.point, axis=self.axis)
        elif phase == 3:
            self.ready = self.pinch.evidence(q, g, tr.shift)
        else:
            # The archival mask represents the rendered final mouth. Leave
            # the separate approach waypoint in the motion planner untouched.
            g = replace(g, mask=slot_mask(g.cue))
        return g, render(front, g)
