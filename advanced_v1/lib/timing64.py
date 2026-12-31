"""Map a relative TCP goal to one controller interval, retaining the existing final veto."""

import numpy as np
from camera.online import RESPONSE
from hybrid.motion import LIMITS, STEP
from hybrid.vision import Reobserve
from connected.execute import checked
from tcp42 import decode


def inverse(q, z):
    v = z[:, 3:6]
    angle = np.linalg.norm(v, axis=1)
    quaternion = np.column_stack(
        (np.cos(angle / 2), v * (0.5 * np.sinc(angle / (2 * np.pi)))[:, None])
    )
    result, ok, _, _ = decode(q, np.column_stack((z[:, :3], quaternion, z[:, 7])))
    return result[:, :7].astype("f").astype(float), ok & (angle < np.pi)


def interval(q, velocity, goal, transit):
    """Intersect step, forecast speed and joint constraints along the requested direction."""
    lead = goal - q
    lo = np.zeros(len(q))
    hi = np.ones(len(q))

    def intersect(origin, direction, left, right):
        nonzero = np.abs(direction) > 1.0e-12
        lhs = np.divide(
            left - origin, direction, where=nonzero, out=np.zeros_like(origin)
        )
        rhs = np.divide(
            right - origin, direction, where=nonzero, out=np.zeros_like(origin)
        )
        lo[:] = np.maximum(lo, np.where(nonzero, np.minimum(lhs, rhs), 0).max(1))
        hi[:] = np.minimum(
            hi,
            np.where(
                nonzero,
                np.maximum(lhs, rhs),
                np.where((origin >= left) & (origin <= right), 1, -1),
            ).min(1),
        )

    bound = np.where(transit, STEP + 0.002, 0.13)[:, None]
    intersect(np.zeros_like(q), lead, -bound, bound)
    jmin, jmax = LIMITS.T
    intersect(q, lead, jmin, jmax)
    # The local response model is affine in the interpolation fraction.
    pos = q.copy()
    delta = np.zeros_like(q)
    drift = velocity.copy()
    gain = np.zeros_like(q)
    for _ in range(3):
        drift = drift + RESPONSE * (q - pos - 2.07 * drift)
        gain = gain + RESPONSE * (lead - delta - 2.07 * gain)
        pos += drift
        delta += gain
        intersect(drift, gain, -STEP, STEP)
        intersect(pos, delta, jmin, jmax)
    return np.where((hi >= lo) & (hi > 0), hi, 0.0)


def timed_goal(q, velocity, z, transit):
    q, velocity, z = (np.asarray(x, float) for x in (q, velocity, z))
    if (
        q.ndim != 2
        or q.shape[1] != 7
        or velocity.shape != q.shape
        or z.shape != (len(q), 8)
        or np.shape(transit) != (len(q),)
        or not all(np.isfinite(x).all() for x in (q, velocity, z))
        or not (np.abs(z[:, 6:]) == 1).all()
    ):
        raise Reobserve("bad TCP goal")
    goal, reachable = inverse(q, z)
    fraction = interval(q, velocity, goal, transit)
    start = ((q >= LIMITS[:, 0]) & (q <= LIMITS[:, 1]) & (abs(velocity) <= STEP)).all(1)
    raw = start & reachable & (fraction == 1)
    # Contact events require the original full target. Never change the grasp point.
    scale = np.where(fraction < 1, 0.96 * fraction, 1)
    candidate = z.copy()
    candidate[:, :6] *= scale[:, None]
    moving = (fraction > 0) & (fraction < 1) & start & reachable & (z[:, 6] < 0)
    valid = raw.copy()
    if moving.any():
        sub, ok = inverse(q[moving], candidate[moving])
        valid[moving] = ok & (
            interval(q[moving], velocity[moving], sub, transit[moving]) == 1
        )
    return candidate, valid, raw, start, reachable


def step(q, velocity, z, boxes, load, *, transit):
    q = np.asarray(q, float)
    if q.shape != (9,):
        raise Reobserve("invalid state")
    tcp, ok, *_ = timed_goal(
        q[None, :7],
        np.asarray(velocity)[None],
        np.asarray(z)[None],
        np.array([transit]),
    )
    if not ok[0]:
        raise Reobserve("no admissible TCP step")
    return checked(q, velocity, tcp[0], boxes, load, transit=transit)
