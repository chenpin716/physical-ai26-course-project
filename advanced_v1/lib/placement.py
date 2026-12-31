"""Fixed front-camera projection for empty destination cues, not source object IDs."""

import numpy as np

from color16.layout import L, SLOTS
from color16.overlay import slot_mask


# OpenGL orientation (w,x,y,z) and lens read from the tableware task and Franka camera.
def project(x, y, z):
    q = np.array((0.00747, 0.00888, 0.64418, 0.76479))
    q /= np.linalg.norm(q)
    point = np.array((x, y, z), dtype=float) - L.FRONT_POSITION
    axis = -q[1:]
    u = 2 * np.cross(axis, point)
    cx, cy, cz = point + q[0] * u + np.cross(axis, u)
    if not np.isfinite((cx, cy, cz)).all() or cz >= 0:
        raise ValueError("invalid projection")
    f = 640 * 55 / 38.11
    return (320 + f * cx / -cz, 240 - f * cy / -cz)


def destination(cue, *, approach=False):
    if cue.target != cue.slot or cue.slot not in SLOTS or cue.level != 0:
        raise ValueError("only empty slots have fixed position cues")
    colour = cue.slot.split("/")[1]
    kind = "bowl" if colour in ("black", "gray") else "cup"
    if cue.text != f"Place the {kind}.":
        raise ValueError("not an empty slot placement")
    # A virtual waypoint above the slot avoids painting the table object
    # occluding the basket floor. The commanded physical slot stays fixed.
    height = {"white": 0.145, "orange": 0.10, "gray": 0.10, "black": 0.10}
    z = L.BASKET_FLOOR_Z + (height[colour] if approach else 0.0)
    xy = project(*SLOTS[cue.slot], z)
    return slot_mask((480, 640), xy, 5)
