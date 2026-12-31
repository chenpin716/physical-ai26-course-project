"""Find where to pinch a leaning bowl, from the front RGB image only.

The upright planner draws a level rim. On a leaning bowl that puts the grasp
point beside the real edge. Here the rim is fitted as a circle that may lean.
The raised end is tried first: it stands clear of the bowl below and of the
neighbours. The two ends of the lean axis, level with the rim centre, are the
fallback. The lowered end is never used: there the edge sinks into the stack.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np

from camera.adv45 import VIEW, L
from hybrid.vision import NORMAL
from refine.scan import rect

SHAPE, LEAN_COST, CLIP, CAP = 4.0, 0.004, 4.0, 12.0
UPRIGHT_SHAPE = -0.16
MAX_LEAN = 50  # beyond this the bowl lies on its side and cannot be pinched from above
RIM_M, GRASP_M, HEIGHT_M = 0.062, 0.057, 0.054
# radius and height of the bowl wall, metres
PROFILE = ((0.033, 0.0), (0.047, 0.008), (0.056, 0.02), (0.061, 0.036), (0.062, 0.054))
A72 = np.arange(72) * 2 * np.pi / 72
CIRCLE = np.stack([np.cos(A72), np.sin(A72), 0 * A72], 1)


def lean(deg, azimuth):
    """Rotation that leans the bowl axis by `deg` towards `azimuth` (radians)."""
    k = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.radians(deg)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


@dataclass(frozen=True)
class Rim:
    deg: float
    azimuth: float
    center: tuple  # rim centre, metres
    score: float
    gain: float  # how much better than the best level rim

    @property
    def axis_angle(self):
        """Direction of the lean axis: rim points at this angle (and opposite) are level with the centre."""
        return self.azimuth + np.pi / 2

    @property
    def root(self):
        return np.array(self.center) - HEIGHT_M * lean(self.deg, self.azimuth)[:, 2]

    def ring(self, radius=GRASP_M, n=96):
        a = np.arange(n) * 2 * np.pi / n
        c = radius * np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        return np.array(self.center) + c @ lean(self.deg, self.azimuth).T


def _outline(center, turn):
    """Outer shape of the whole bowl in the image (convex hull of its profile rings)."""
    rings = np.concatenate([r * CIRCLE[::3] + [0, 0, h - HEIGHT_M] for r, h in PROFILE])
    return cv2.convexHull(VIEW.project(np.asarray(center) + rings @ turn.T).astype(np.float32))[:, 0]


class _Scorer:
    """Rates a pose by its outer shape against the SAM mask and its rim against image edges.

    The outer shape alone cannot tell the rim from the body, and edges alone let
    the rim snap to the outer shape. A mask may include lower bowls of the
    stack, so missing pixels only count above the rim centre.
    """

    def __init__(self, rgb, mask):
        x, y, w, h = rect(mask)
        self.x0, self.y0 = max(0, x - 24), max(0, y - 24)
        s = np.s_[self.y0 : y + h + 24, self.x0 : x + w + 24]
        # The lip of a dark or pale bowl is far weaker than the outline of the bowl against
        # the table. Equalise the crop and cap the response so both count alike.
        g = cv2.cvtColor(rgb[s], cv2.COLOR_RGB2GRAY)
        g = cv2.createCLAHE(CLIP, (3, 3)).apply(g).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), 0.8)
        e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) / 8
        self.edge = np.minimum(e / CAP, 1.0)
        self.mask = mask[s].astype(np.uint8)
        self.rows = np.cumsum(self.mask.sum(1))

    def shape(self, centers, turn):
        off = np.array([self.x0, self.y0])
        mid = VIEW.project(centers) - off
        hull = _outline(centers[0], turn) - off - mid[0]
        out = np.empty(len(centers))
        for i, m in enumerate(mid):
            a = np.zeros_like(self.mask)
            cv2.fillConvexPoly(a, np.rint(hull + m - 0.5).astype(np.int32), 1)
            both = a & self.mask
            row = int(np.clip(m[1], 0, len(self.rows) - 1))
            inside = both.sum() / max(1, a.sum())
            covered = both[: row + 1].sum() / max(1, self.rows[row])
            out[i] = inside + covered - 2
        return out

    def __call__(self, centers, deg, azimuth):
        turn = lean(deg, azimuth)
        off = np.array([self.x0, self.y0])
        ring = RIM_M * CIRCLE @ turn.T
        uv = VIEW.project((centers[:, None] + ring).reshape(-1, 3)).reshape(len(centers), 72, 2) - off
        v = cv2.remap(self.edge, uv[..., 0].astype(np.float32) - 0.5, uv[..., 1].astype(np.float32) - 0.5, cv2.INTER_LINEAR)
        edge = v.mean(1) + 0.5 * np.percentile(v, 20, axis=1)
        s = edge + SHAPE * self.shape(centers, turn)
        j = int(s.argmax())
        return float(s[j]), centers[j]


def fit(rgb, mask, level):
    """`level` fixes the height. Size alone cannot: 1 px of radius is about 4 cm of distance.

    A round bowl rolls about a point close to its rim centre, so that centre keeps the
    height it has when the bowl stands upright on the same stack.
    """
    best_at = _Scorer(rgb, mask)
    x, y, w, h = rect(mask)
    z = L.TABLE_Z + HEIGHT_M + level * L.BOWL_STACK_STEP
    base = VIEW.inverse([x + w / 2, y + 0.4 * w], z)[0]
    grid = lambda xs, ys, zs: np.array([(a, b, c) for a in xs for b in ys for c in zs])
    coarse = base + grid(np.arange(-0.02, 0.021, 0.01), np.arange(-0.03, 0.031, 0.01), (-0.006, 0.006))
    upright = best_at(coarse, 0, 0.0)
    rows = [(upright[0], 0.0, 0.0, upright[1])]
    for deg in range(10, MAX_LEAN + 1, 10):
        for az in np.arange(12) * np.pi / 6:
            s, c = best_at(coarse, deg, az)
            rows.append((s - LEAN_COST * deg, float(deg), float(az), c))
    fine = grid(*(np.arange(-0.006, 0.0061, 0.003),) * 2, (-0.004, 0, 0.004))
    flat = best_at(upright[1] + fine, 0, 0.0)[0]
    best = None
    for s, deg, az, c in sorted(rows, key=lambda r: -r[0])[:3]:
        for d in (deg - 5, deg, deg + 5):
            for a in (az - np.pi / 12, az, az + np.pi / 12):
                if not 0 <= d <= MAX_LEAN:
                    continue
                t, p = best_at(c + fine, d, a)
                if best is None or t - LEAN_COST * d > best[0]:
                    best = (t - LEAN_COST * d, d, a, p)
    t, d, a, p = best
    return Rim(float(d), float(a % (2 * np.pi)), tuple(map(float, p)), t, t - flat)


MIN_LEAN, MIN_GAIN = 20.0, 0.2


def looks_upright(rgb, mask, xy, level):
    """Cheap test: does an upright bowl at the scanned position explain the mask outline?"""
    z = L.TABLE_Z + HEIGHT_M + level * L.BOWL_STACK_STEP
    c = np.array([xy[0], xy[1], z])
    grid = c + np.array([(a, b, 0.0) for a in (-0.005, 0, 0.005) for b in (-0.005, 0, 0.005)])
    return _Scorer(rgb, mask).shape(grid, np.eye(3)).max() >= UPRIGHT_SHAPE


def mark_leaning(rgb, targets, failed_xy=()):
    """Attach `lean` to leaning bowls and move them to their real rim centre. Upright bowls are untouched."""
    for t in targets:
        if t.kind != "bowl":
            continue
        near = [f for f in failed_xy if np.hypot(t.est_x - f[0], t.est_y - f[1]) < 0.055]
        doubt = str(t.uid).startswith("sam") or bool(near)
        if not doubt and looks_upright(rgb, t.mask, (t.est_x, t.est_y), t.est_level):
            continue
        rim = fit(rgb, t.mask, t.est_level)
        shift = float(np.hypot(rim.center[0] - t.est_x, rim.center[1] - t.est_y))
        if rim.deg >= MIN_LEAN and rim.gain >= MIN_GAIN and shift <= 0.045:
            t.lean = rim
            t.tried = sorted({int(k) for f in near for k in f[2]})
            t.est_x, t.est_y = rim.center[:2]
    return targets


MAX_RAISED = 40  # a steeper wall crosses the fingers at more than about 37 degrees


def rim_point(rim, k, along=0.0):
    """Point on the real rim in planner direction `k`, moved `along` metres round the rim."""
    turn = lean(rim.deg, rim.azimuth)
    n = turn.T @ np.r_[NORMAL[k], -(turn[:2, 2] @ NORMAL[k]) / turn[2, 2]]
    a = np.arctan2(n[1], n[0]) + along / GRASP_M
    return np.array(rim.center) + GRASP_M * turn @ [np.cos(a), np.sin(a), 0.0]


def rim_visible(target, k):
    """Is the rim around the grasp point on this bowl's own visible pixels?

    The SAM mask stops where another object covers the bowl. Checks 12 mm to either side too,
    about one finger width.
    """
    ring = np.array([rim_point(target.lean, k, mm / 1000) for mm in (-12, -6, 0, 6, 12)])
    u, v = np.rint(VIEW.project(ring)).astype(int).T
    if u.min() < 0 or v.min() < 0 or u.max() > 639 or v.max() > 479:
        return False
    near = cv2.dilate(target.mask.view(np.uint8), np.ones((5, 5), np.uint8))
    return bool(near[v, u].sum() >= 4 and near[v[2], u[2]])


class _Level(float):
    """Height between two stack levels. Counts as the lower one where whole bowls are counted."""

    def __index__(self):
        return int(self)


@contextmanager
def raised_end(target, step=0):
    """Plan the pinch at the raised end, or `step` bins of 15 degrees beside it. The planner knows level rims only, so it gets an
    upright bowl whose edge touches the raised edge: same point, same height.
    `guard` leaves only that bin. The target is restored unless the caller sets `keep`.
    """
    rim = target.lean
    old = target.est_x, target.est_y, target.est_level, target.est_height
    away = -np.array([np.cos(rim.azimuth), np.sin(rim.azimuth)])
    k = (int(np.argmax(NORMAL @ away)) + step) % 24
    top = rim_point(rim, k)
    pose = SimpleNamespace(bin=k, keep=False, guard=[i for i in range(24) if min((i - k) % 24, (k - i) % 24) > 1])
    target.est_x, target.est_y = map(float, top[:2] - GRASP_M * NORMAL[k])
    target.est_level = _Level((float(top[2]) - L.TABLE_Z - HEIGHT_M) / L.BOWL_STACK_STEP)
    target.est_height = HEIGHT_M + target.est_level * L.BOWL_STACK_STEP
    try:
        yield pose
    finally:
        if not pose.keep:
            target.est_x, target.est_y, target.est_level, target.est_height = old


def grip_guards(target):
    """Rim bins (of 24) to leave out so that the pinch stays at an end of the lean axis, tightest first.

    The planner also drops the neighbours of every bin named here.
    """
    rim = getattr(target, "lean", None)
    if rim is None:
        return []
    bins = np.arctan2(NORMAL[:, 1], NORMAL[:, 0])  # bin 0 points along +y, not +x
    d = np.abs((bins - rim.axis_angle + np.pi / 2) % np.pi - np.pi / 2) / (np.pi / 12)
    return [np.flatnonzero(d > keep + 1).tolist() for keep in (0.5, 1.0, 2.0)]
