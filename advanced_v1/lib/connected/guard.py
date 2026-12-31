"""Reserve space for the next exposed surface using RGB geometry only."""

import numpy as np
from color16.layout import BINS
from hybrid.vision import NORMAL
from hybrid.motion import BOWL_R

# A disturbance scenario, not a promise of physical clearance.
DRIFT = 0.040
CUP_HALF = (
    np.array([0.045, 0.060]) + 0.012
)  # compact placed slot with scene_boxes uncertainty
RESERVE = 1.0


def wall(target):
    if target.kind != "bowl":
        return None
    x, y, w, d = BINS["red"]
    xy = np.array([target.est_x - x, target.est_y - y])
    v = xy - np.clip(xy, [-w / 2, -d / 2], [w / 2, d / 2])
    distance = np.linalg.norm(v)
    if distance > BOWL_R[-1] + 0.012 + DRIFT:
        return None
    if not distance:
        return np.zeros(2)
    return v / distance


def cost(targets, slots, consumed):
    """Charge only when filling the slot BEFORE removing a vulnerable column."""
    masks = np.arange(1 << len(targets))
    values = np.zeros((len(masks), len(slots)))
    if not any(consumed):
        return values
    for i, t in enumerate(targets):
        if wall(t) is None:
            continue
        # Dilate the upright cup envelope by tracking reserve and possible drift.
        d = np.maximum(np.abs(slots - [t.est_x, t.est_y]) - CUP_HALF, 0)
        covered = np.asarray(consumed) & (
            np.linalg.norm(d, axis=1) <= BOWL_R[-1] + DRIFT
        )
        values[np.ix_((masks & (1 << i)) != 0, covered)] += RESERVE
    return values


def restrictions(target):
    normal = wall(target)
    if normal is None or not target.est_level:
        return []
    # contact_candidates also suppresses the adjacent 15-degree bins.
    # Try a 45 degree cone first and widen without admitting the wall-facing side.
    dot = NORMAL @ normal
    return [np.flatnonzero(dot < limit).tolist() for limit in (0.26, -1e-8)]
