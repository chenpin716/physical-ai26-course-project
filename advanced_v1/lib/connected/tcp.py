"""8D policy space: base-frame TCP delta, rotation vector, grip transition, grip sign."""

import numpy as np
from tcp42 import encode, decode
from hybrid.vision import Reobserve


def labels(q, a, event):
    z = encode(q, a)
    v = z[:, 4:7]
    s = np.linalg.norm(v, axis=1)
    factor = 2 * np.arctan2(s, z[:, 3]) / np.maximum(1.0e-12, s)
    return np.column_stack([z[:, :3], v * factor[:, None], event, z[:, 7]]).astype(
        np.float32
    )


def commands(q, z):
    z = np.asarray(z, float)
    if z.ndim != 2 or z.shape[1] != 8 or not np.isfinite(z).all():
        raise Reobserve("malformed TCP output")
    rv = z[:, 3:6]
    rad = np.linalg.norm(rv, axis=1)
    if (rad >= np.pi).any():
        raise Reobserve("ambiguous TCP rotation")
    a = np.column_stack(
        [
            z[:, :3],
            np.cos(rad / 2),
            rv * (0.5 * np.sinc(rad / (2 * np.pi)))[:, None],
            z[:, 7],
        ]
    )
    try:
        result, ok, _, _ = decode(np.repeat(np.asarray(q[:7])[None], len(a), axis=0), a)
    except ValueError as exc:
        raise Reobserve("TCP inverse kinematics") from exc
    if not ok.all():
        raise Reobserve("unreachable TCP target")
    return result.astype(np.float32)
