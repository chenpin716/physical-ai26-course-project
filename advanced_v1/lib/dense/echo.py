"""Reject a narrow duplicate only when its projected foreground is physically contradicted."""

import numpy as np
from camera.adv45 import VIEW, L
from refine.scan import rect
from .arc import ring


def contradicted(gray, mask, color, picks):
    anchors = [(m, xy) for c, m, xy, _, _ in picks if c == color]
    if color != "white" or len(anchors) != 4:
        return False
    x, y, w, h = rect(mask)
    if not (16 <= w < 30 and 40 < h < 66):
        return False

    # A translucent duplicate has a weaker body-to-lip contrast than each
    # confirmed cup. Never discard a physical observation just to meet a count.
    def contrast(m):
        return np.ptp(np.percentile(gray[m], [10, 90]))

    if contrast(mask) >= 0.8 * min(contrast(m) for m, _ in anchors):
        return False
    peak = np.flatnonzero(mask[y])
    if len(peak) < 2 or np.ptp(peak) > 10:
        return False
    # Vary the back apex by several pixels. Every hypothesised cup must
    # interpenetrate a farther cup whose intact lip is actually in front.
    du, dv = np.mgrid[-3:4, -1:2].reshape(2, -1)
    pos = VIEW.inverse(np.c_[np.median(peak) + du, y + dv], L.TABLE_Z + 0.097) + [
        0,
        0.033,
        0,
    ]
    uv = np.rint(VIEW.project(pos[:, None] + ring(0.029, 48))).astype(int)
    if np.any(uv < 0) or np.any(uv >= [640, 480]):
        return False
    covered = np.zeros(len(pos), bool)
    for m, xy in anchors:
        delta = pos[:, :2] - xy
        covered |= (
            (delta[:, 1] > 0.012)
            & (np.linalg.norm(delta, axis=1) < 0.063)
            & (m[uv[:, :, 1], uv[:, :, 0]].mean(1) > 0.15)
        )
    return bool(covered.all())
