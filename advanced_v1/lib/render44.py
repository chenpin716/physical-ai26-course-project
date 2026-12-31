"""Deterministic full-resolution RGB prompts shared by the collector and policy."""

import base64
import cv2
import numpy as np
from connected.binding import pack as encode
from hybrid.records import decode
from hybrid.vision import Reobserve
from tuning.cues import OnlineGuide, target

VERSION = "adv45-single-contrast-v1"
INK = (14, 19, 41)
WHITE = (255, 255, 255)
AMBER = (255, 232, 0)
ORANGE = (255, 84, 0)
PINK = (255, 48, 204)
AA = cv2.LINE_AA


def pixel(p):
    return tuple(np.rint(p).astype(int))


def slot_mask(cue):
    _, perimeter = target(cue)
    mask = np.zeros((480, 640), np.uint8)
    cv2.fillPoly(mask, [perimeter], 1)
    return mask.view(bool)


def render(front, g):
    # Preserve the validated camera, command, slot and live-mask checks.
    legacy = OnlineGuide.from_current(g).render(front, g.tick, g.cue)
    if g.cue.text.startswith("Pick"):
        if g.choice is None:
            return legacy
        # Use the observed mask, without the legacy dot and axis.
        from color16.overlay import overlay

        out = overlay(front, g.mask)
        p = np.asarray(g.point)
        axis = np.asarray(g.axis)
        if (
            p.shape != (2,)
            or axis.shape != (2, 2)
            or not np.isfinite(np.r_[p, axis.ravel()]).all()
        ):
            raise Reobserve("invalid grip geometry")
        d = axis[1] - axis[0]
        if np.linalg.norm(d) < 3:
            raise Reobserve("degenerate grip axis")
        d = d / np.linalg.norm(d)
        # Inward arrows are screen symbols, not a commanded jaw aperture.
        for color, width in ((INK, 8), (AMBER, 4)):
            for side in (-1, 1):
                cv2.arrowedLine(
                    out,
                    pixel(p + side * 27 * d),
                    pixel(p + side * 10 * d),
                    color,
                    width,
                    AA,
                    tipLength=0.44,
                )
        for radius, color in ((8, INK), (7, WHITE), (5, ORANGE)):
            cv2.circle(out, pixel(p), radius, color, -1, AA)
        return out
    if not np.array_equal(slot_mask(g.cue), g.mask):
        raise Reobserve("wrong landing mask")
    center, rim = target(g.cue)
    out = front.copy()
    # Retain gaps so the carried rim and fingers are visible at alignment.
    for color, width in ((INK, 8), (PINK, 4)):
        for k in range(0, 96, 24):
            arc = rim[np.arange(k - 7, k + 8) % 96]
            cv2.polylines(out, [arc], False, color, width, AA)
    for radius, color in ((7, INK), (5, WHITE), (3, PINK)):
        cv2.circle(out, pixel(center), radius, color, -1, AA)
    return out


def pack(g, choice, slot, mode):
    return dict(encode(g, choice, slot, mode), version=VERSION)


def validate(row, tick, command, front, prompted):
    if row.get("version") != VERSION:
        raise ValueError("incompatible RGB prompt")
    g = decode(dict(row, mask=base64.b64decode(row["mask"], validate=True)))
    mode = (
        ("source" if g.choice is not None else "flow")
        if g.cue.text.startswith("Pick")
        else "slot"
    )
    if (
        g.tick + 60 != tick
        or g.cue.text != command
        or g.cue.slot != row["slot"]
        or mode != row["mode"]
        or (g.choice is not None and g.choice != row["choice"])
        or not np.array_equal(render(front, g), prompted)
    ):
        raise ValueError("inconsistent RGB prompt")
