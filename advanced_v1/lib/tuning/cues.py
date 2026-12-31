"""Adv45 placement v2. Reproject the expected final mouth using only a current SADP cue."""

import cv2
import numpy as np
import torch
from camera import ADV45
from camera.adv45 import VIEW, _slot_projection
from color16.layout import SLOTS, L, BASKET_PROFILE
from hybrid.learning import PromptReader
from hybrid.records import decode
from hybrid.vision import Guide, Reobserve

VERSION = "adv45-final-mouth-v2"


def target(cue):
    color = cue.slot.split("/")[1]
    cup = color in ("white", "orange")
    z = L.BASKET_FLOOR_Z + (0.097 if cup else 0.054 + cue.level * L.BOWL_STACK_STEP)
    radius = 0.033 if cup else L.BOWL_RADIUS
    theta = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    xyz = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    uv = VIEW.project(np.array([*SLOTS[cue.slot], z]) + radius * xyz)
    return np.array(_slot_projection(color, cue.slot, cue.level)), np.rint(uv).astype(
        np.int32
    )


def draw(front, cue):
    center, perimeter = target(cue)
    out = front.copy()
    # Opposite arcs leave the gripper and the carried rim visible.
    for k in range(0, 96, 24):
        arc = perimeter[(np.arange(k - 8, k + 9) % 96)]
        cv2.polylines(out, [arc], False, (0, 255, 255), 3, cv2.LINE_AA)
    cv2.circle(
        out, tuple(np.rint(center).astype(int)), 4, (0, 255, 255), -1, cv2.LINE_AA
    )
    return out


class OnlineGuide(Guide):
    """Drop-in guide for Hybrid.advance. Keep the normal visibility and hold checks."""

    @classmethod
    def from_current(cls, guide):
        return cls(**vars(guide))

    def render(self, front, tick, cue):
        if (
            self.tick != tick
            or self.cue != cue
            or self.profile != ADV45
            or BASKET_PROFILE != "farther"
            or front.dtype != np.uint8
            or front.shape != (480, 640, 3)
            or self.mask.shape != front.shape[:2]
            or self.mask.dtype != bool
            or not self.mask.any()
        ):
            raise Reobserve("mismatched Adv45 observation")
        if cue.text.startswith("Pick"):
            return super().render(front, tick, cue)
        if (
            cue.slot not in SLOTS
            or self.choice is not None
            or self.point
            or type(cue.level) is not int
            or not 0 <= cue.level <= 3
        ):
            raise Reobserve("invalid placement")
        cup = cue.slot.split("/")[1] in ("white", "orange")
        command = (
            "Place the cup."
            if cup
            else "Stack the bowl."
            if cue.level
            else "Place the bowl."
        )
        if command != cue.text or (cup and cue.level):
            raise Reobserve("mismatched placement cue")
        return draw(front, cue)


class TrainingReader(PromptReader):
    """Keep the original frame identity checks, replacing only the placement view."""

    def apply(self, sample):
        checked = super().apply(sample)
        if sample["task"].startswith("Pick"):
            return checked
        key = "observation.images.front"
        front = sample[key]
        raw = (front.permute(1, 2, 0) * 255).round().byte().cpu().numpy()
        i, t = int(sample["episode_index"]), int(sample["frame_index"])
        group, pos = divmod(t, 128)
        guide = OnlineGuide.from_current(decode(self.read(i, group)[pos]))
        view = guide.render(raw, t, guide.cue)
        return {**sample, key: torch.from_numpy(view).permute(2, 0, 1).to(front) / 255}
