"""Shared direct TCP actuation. No trajectory generator, object pose or target tracking."""

import numpy as np
from camera.online import RESPONSE
from hybrid.motion import STEP, clear, LIMITS
from hybrid.vision import Reobserve
from .tcp import commands


def checked(q, velocity, tcp, boxes, load, *, transit):
    """One fresh action. Return the exact IK output or reject the entire step."""
    q = np.asarray(q, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    tcp = np.asarray(tcp, dtype=float)
    if (
        q.shape != (9,)
        or velocity.shape != (7,)
        or tcp.shape != (8,)
        or not np.isfinite(np.r_[q, velocity, tcp]).all()
        or tcp[7] not in (-1.0, 1.0)
        or tcp[6] not in (-1.0, 1.0)
    ):
        raise Reobserve("invalid TCP action")
    a = commands(q, tcp[None])[0]
    goal = a[:7].astype(float)
    start = q[:7]
    if (
        abs(goal - start).max() > (STEP + 0.002 if transit else 0.13)
        or (goal < LIMITS[:, 0]).any()
        or (goal > LIMITS[:, 1]).any()
        or not clear(np.stack([start, goal]), boxes, load)
    ):
        raise Reobserve("TCP command outside safe sweep")
    path = [start]
    for _ in range(3):
        velocity = velocity + RESPONSE * (goal - path[-1] - 2.07 * velocity)
        if abs(velocity).max() > STEP:
            raise Reobserve("TCP speed forecast")
        path.append(path[-1] + velocity)
    if not clear(np.stack(path), boxes, load):
        raise Reobserve("TCP predicted sweep blocked")
    return a
