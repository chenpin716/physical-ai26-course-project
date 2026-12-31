"""Offline delta TCP codec. No scene, item pose, sensor or actuator access."""

import numpy as np
from hybrid.motion import LIMITS, fk, _BASE_R

# One fixed reference point along the hand axis for both cups and bowls.
TCP = 0.084


def geometry(q):
    nodes, r, axes = fk(q)
    tip = nodes[:, -1] + TCP * r[:, :, 2]
    J = np.concatenate([np.cross(axes, tip[:, None] - nodes[:, 1:8]), axes], axis=-1)
    return tip, r, J.swapaxes(-1, -2)


def quat(r):
    # The near-skill contract excludes half turns. Use the positive-w hemisphere.
    w = np.sqrt(np.maximum(0, 1 + np.trace(r, axis1=1, axis2=2))) / 2
    if np.any(w < 1.0e-6):
        raise ValueError("ambiguous rotation")
    x = r - r.swapaxes(1, 2)
    return np.column_stack([w, x[:, [2, 0, 1], [1, 2, 0]] / (4 * w[:, None])])


def rot(z):
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    if np.any(norm < 1e-6):
        raise ValueError("zero quaternion")
    w, x, y, t = (z / norm).T
    return np.stack(
        [
            1 - 2 * (y * y + t * t),
            2 * (x * y - w * t),
            2 * (x * t + w * y),
            2 * (x * y + w * t),
            1 - 2 * (x * x + t * t),
            2 * (y * t - w * x),
            2 * (x * t - w * y),
            2 * (y * t + w * x),
            1 - 2 * (x * x + y * y),
        ],
        axis=1,
    ).reshape(-1, 3, 3)


def inputs(q, a):
    q, a = np.asarray(q, float), np.asarray(a, float)
    if (
        q.ndim != 2
        or q.shape[1] != 7
        or a.shape != (len(q), 8)
        or not np.isfinite(q).all()
        or not np.isfinite(a).all()
    ):
        raise ValueError("invalid batch")
    return q, a


def encode(q, a):
    """Each future action is relative to the same pre-action measured q."""
    q, a = inputs(q, a)
    p, r, _ = geometry(q)
    goal, g, _ = geometry(a[:, :7])
    dr = _BASE_R.T @ g @ r.swapaxes(1, 2) @ _BASE_R
    return np.column_stack([(goal - p) @ _BASE_R, quat(dr), a[:, 7]])


def decode(q, z):
    """Damped IK from measured joints. Never issue unchecked results to a robot."""
    q, z = inputs(q, z)
    p, r, _ = geometry(q)
    goal = p + z[:, :3] @ _BASE_R.T
    g = _BASE_R @ rot(z[:, 3:7]) @ _BASE_R.T @ r
    x = q.copy()
    for i in range(9):
        y, h, J = geometry(x)
        dp = goal - y
        dw = quat(g @ h.swapaxes(1, 2))
        angle = 2 * np.arccos(np.clip(dw[:, 0], 0, 1))
        dist = np.linalg.norm(dp, axis=1)
        if i == 8 or ((angle < 1.0e-6) & (dist < 1.0e-7)).all():
            break
        residual = np.column_stack([dp, 2 * dw[:, 1:]])
        jt = J.swapaxes(1, 2)
        dq = jt @ np.linalg.solve(J @ jt + 1e-6 * np.eye(6), residual[:, :, None])
        x += dq[:, :, 0]
    ok = (
        (dist < 0.0001)
        & (angle < 0.001)
        & ((x >= LIMITS[:, 0]) & (x <= LIMITS[:, 1])).all(axis=1)
    )
    return np.column_stack([x, z[:, 7]]), ok, dist, angle
