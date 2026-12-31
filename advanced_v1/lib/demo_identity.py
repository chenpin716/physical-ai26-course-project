"""Select an existing RGB proposal for a recorded demonstration only."""
import cv2
import numpy as np


def changed_sources(rgb, later, color, candidates):
    changes = []
    # Pale gray bowls on the beige table and black bowls stacked on black bowls
    # have lower interior contrast; include a narrow rim top band + front wall.
    thresh = 16 if color == "gray" else 22
    for c in candidates:
        if c.color != color:
            continue
        y, x = c.mask.nonzero()
        extra_down = 12 if color in ("black", "gray") else 0
        extra_up = 4 if color in ("black", "gray") else 0
        y0 = max(0, int(y.min()) - extra_up)
        y1 = min(rgb.shape[0], int(y.max()) + 1 + extra_down)
        roi = np.s_[y0:y1, x.min() : x.max() + 1]
        evidence = np.zeros((y1 - y0, int(x.max() - x.min() + 1)), dtype=bool)
        evidence[int(y.min()) - y0 : int(y.max()) + 1 - y0] = c.mask[
            y.min() : y.max() + 1, x.min() : x.max() + 1
        ]
        if extra_down or extra_up:
            col_any = c.mask[y.min() : y.max() + 1, x.min() : x.max() + 1].any(axis=0)
            if extra_down:
                evidence[-extra_down:] = col_any
            if extra_up:
                evidence[:extra_up] = col_any
        delta = np.stack([cv2.absdiff(rgb[roi], other[roi]).max(axis=2) for other in later])
        change = float((np.median(delta, axis=0)[evidence] > thresh).mean())
        changes.append((change, c.mask))
    return sorted(changes, key=lambda a: -a[0])


def select_demonstrated(rgb, later, color, candidates):
    # Fail closed on a static scene or multiple moving targets.
    ranked = changed_sources(rgb, later, color, candidates)
    if not ranked:
        return None
    if len(ranked) == 1:
        return ranked[0][1] if ranked[0][0] > 0.25 else None
    if ranked[0][0] <= 0.35 or ranked[0][0] - ranked[1][0] <= 0.20:
        return None
    return ranked[0][1]
