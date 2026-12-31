"""Current-frame mask boundaries and exposed bowl columns. No object-state input."""

import cv2
import numpy as np
from color16.controller import KINDS
from color16.tracker import Candidate


def exclusive(candidates):
    from .vision import Reobserve

    if not candidates:
        return candidates
    if len(candidates) > 16 or any(
        sum(c.color == name for c in candidates) > 4 for name in KINDS
    ):
        raise Reobserve("too many V1 instances")
    counts = np.zeros_like(candidates[0].mask, dtype=np.uint8)
    for c in candidates:
        counts += c.mask
    conflict = counts > 1
    if not conflict.any():
        return candidates
    result = []
    for c in candidates:
        disputed = c.mask & conflict
        if not disputed.any():
            result.append(c)
            continue
        interior = cv2.erode(c.mask.view(np.uint8), np.ones((5, 5), np.uint8))
        if np.any(interior & disputed) or disputed.sum() > 0.08 * c.mask.sum():
            raise Reobserve("ambiguous mask interiors")
        m = c.mask & ~conflict
        if cv2.connectedComponents(m.view(np.uint8))[0] != 2:
            raise Reobserve("disputed pixels split an instance")
        result.append(Candidate(c.color, m))
    return result


def columns(visible, carried_uid=None, *, elevated=False):
    """Return top UID -> (bottom pixel exclusive, number of visible masks)."""
    from .vision import Reobserve

    groups = []
    for uid, ob in visible.items():
        if uid == carried_uid or KINDS[ob.color] != "bowl":
            continue
        x, y, w, h = cv2.boundingRect(ob.mask.view(np.uint8))
        groups.append((y, x + w / 2, y + h, w, uid))
    stacks = []
    for y, cx, end, w, uid in sorted(groups):
        matches = [
            s
            for s in stacks
            if abs(cx - s[0][1]) <= 0.25 * max(w, s[0][3]) and y <= s[-1][2] + 4
        ]
        if not matches:
            stacks.append([(y, cx, end, w, uid)])
            continue
        if len(matches) != 1:
            raise Reobserve("ambiguous bowl columns")
        stack = matches[0]
        prev = stack[-1]
        # A tapered wall can extend upward at the sides. For lower bands
        # require the calibrated vertical centroid pitch as independent evidence.
        separation = y - prev[0] >= 6
        if elevated and not separation and len(stack) >= 2 and y > prev[0]:

            def mean_row(key):
                mask = visible[key].mask.view(np.uint8)
                moment = cv2.moments(mask, binaryImage=True)
                return moment["m01"] / moment["m00"]

            separation = (
                8 <= mean_row(uid) - mean_row(prev[-1]) <= 15
                and abs(cx - prev[1]) <= 0.1 * w
            )
        if (
            len(stack) >= 4
            or end - prev[2] < 6
            or not separation
            or w < 0.55 * stack[0][3]
            or w > 1.2 * stack[0][3]
        ):
            raise Reobserve("inconsistent bowl layers")
        stack.append((y, cx, end, w, uid))
    return {s[0][-1]: (s[-1][2], len(s)) for s in stacks}
