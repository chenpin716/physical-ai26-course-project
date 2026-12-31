"""Certify a shorter transit on the actual TCP path when joint interpolation fails."""

import numpy as np
from hybrid.vision import Reobserve
from timing64 import timed_goal, interval, inverse
from connected.execute import checked


def project(q, velocity, z, transit):
    candidate, valid, _, within, ik = timed_goal(q, velocity, z, transit)
    # The linearized fraction need not be feasible after nonlinear IK.
    # Never search after contact, sweep, initial state or full-goal IK rejections.
    indices = np.flatnonzero(
        transit
        & ~valid
        & within
        & ik
        & (z[:, 6] < 0)
        & np.any(candidate[:, :6] != 0, axis=1)
    )
    if not len(indices):
        return candidate, valid
    original = candidate[indices].copy()
    trial = original.copy()
    low, high = np.zeros(len(indices)), np.ones(len(indices))
    sub, v, mode = q[indices], velocity[indices], transit[indices]
    for _ in range(7):
        alpha = (low + high) / 2
        trial[:, :6] = original[:, :6] * alpha[:, None]
        target, ok = inverse(sub, trial)
        feasible = ok & (interval(sub, v, target, mode) == 1)
        low[feasible] = alpha[feasible]
        high[~feasible] = alpha[~feasible]
    trial[:, :6] = original[:, :6] * low[:, None]
    # Recheck the exact candidate without accepting a second approximation.
    _, _, raw, _, _ = timed_goal(sub, v, trial, mode)
    take = (low > 0) & raw
    candidate[indices[take]] = trial[take]
    valid[indices[take]] = True
    return candidate, valid


def step(q, velocity, z, boxes, load, *, transit):
    q = np.asarray(q, float)
    if q.shape != (9,):
        raise Reobserve("invalid state")
    tcp, valid = project(
        q[None, :7],
        np.asarray(velocity)[None],
        np.asarray(z)[None],
        np.array([transit]),
    )
    if not valid[0]:
        raise Reobserve("no admissible TCP step")
    return checked(q, velocity, tcp[0], boxes, load, transit=transit)
