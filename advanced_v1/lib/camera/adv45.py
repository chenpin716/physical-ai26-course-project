"""Explicit Opt-in for the Adv Color16 camera review. Never changes global config."""

from copy import deepcopy

import cv2
import numpy as np

from color16.closed_loop import DetectedTarget
from color16.controller import KINDS
from color16.layout import L, SLOTS
from color16.overlay import slot_mask
from .geometry import Front

VIEW = Front.elevated(45)
TASK = "Diagnostic-Color16-Scene-v0"


def configure(cfg, task_id):
    if task_id != TASK:
        raise ValueError("only Diagnostic Color16 is supported")
    out = deepcopy(cfg)
    front = out.scene.front
    if (
        front.width,
        front.height,
        front.spawn.focal_length,
        front.spawn.horizontal_aperture,
        front.offset.convention,
    ) != (640, 480, 55, 38.11, "opengl"):
        raise ValueError("unexpected front camera calibration")
    front.offset.pos = tuple(map(float, VIEW.position))
    front.offset.rot = tuple(map(float, VIEW.quaternion))
    return out


def project_point(x, y, z):
    return tuple(VIEW.project([x, y, z]))


def _slot_projection(color, slot, level):
    if slot.split("/")[1] != color or not 0 <= level <= 3:
        raise ValueError("slot mismatch")
    h = 0.097 if KINDS[color] == "cup" else 0.054 + level * L.BOWL_STACK_STEP
    return project_point(*SLOTS[slot], L.BASKET_FLOOR_Z + h)


def destination_mask(cue):
    c = cue.slot.split("/")[1]
    # Keep the V1 approach waypoint distinct from the physical rim used as release evidence.
    h = (0.145 if c == "white" else 0.10) + cue.level * L.BOWL_STACK_STEP
    return slot_mask(
        (480, 640), project_point(*SLOTS[cue.slot], L.BASKET_FLOOR_Z + h), 5
    )


def fit_rim(points, color, *, raster=False):
    """Fit a known-radius visible rim in each possible horizontal plane, in metres."""
    from hybrid.vision import Reobserve

    points = np.asarray(points, float)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < 18
        or not np.isfinite(points).all()
    ):
        raise Reobserve("insufficient rim")
    cup = KINDS[color] == "cup"
    radius = 0.033 if cup else L.BOWL_RADIUS
    candidates = []
    for level in range(1 if cup else 4):
        h = (0.097 if cup else 0.054) + level * L.BOWL_STACK_STEP
        xy = VIEW.inverse(points, L.TABLE_Z + h)[:, :2]
        origin = xy.mean(0)
        d = xy - origin
        center = origin + np.linalg.lstsq(2 * d, (d * d).sum(1), rcond=None)[0]
        delta = xy - center
        angle = np.arctan2(delta[:, 1], delta[:, 0])
        if np.diff(np.sort(angle), append=angle.min() + 2 * np.pi).max() > np.pi * 0.8:
            continue
        residual = abs(np.linalg.norm(delta, axis=1) - radius)
        # A half-pixel edge bias can imitate one stack step. Require a tight
        # mean radius agreement as well as a small RMS residual on both edges.
        if (
            raster
            and not cup
            and abs(np.linalg.norm(delta, axis=1).mean() - radius)
            > radius * L.BOWL_STACK_STEP / (6 * (VIEW.position[2] - L.TABLE_Z - h))
        ):
            continue
        candidates.append((float(np.mean(residual**2)), level, center, h))
    candidates.sort(key=lambda x: x[0])
    if not candidates or candidates[0][0] > 0.002**2:
        raise Reobserve("unreliable rim geometry")
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.0005**2:
        raise Reobserve("uncertain stack level")
    _, level, xy, h = candidates[0]
    return xy, level, h


def rim_from_rgb(front, mask, color):
    """Search for closed RGB lip edges inside a fresh SAM region, not the whole silhouette."""
    from hybrid.vision import Reobserve

    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    if w < 12 or h < 8 or x <= 0 or y <= 0 or x + w >= 640 or y + h >= 480:
        raise Reobserve("clipped or tiny instance")
    left, top = max(0, x - 4), max(0, y - 4)
    roi = np.s_[top : y + h + 4, left : x + w + 4]
    edges = cv2.Canny(cv2.cvtColor(front[roi], cv2.COLOR_RGB2GRAY), 24, 70)
    edges[cv2.dilate(mask[roi].view(np.uint8), np.ones((5, 5), np.uint8)) == 0] = 0
    contours, hierarchy = cv2.findContours(edges, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    found = []
    for i, contour in enumerate(contours):
        child = hierarchy[0, i, 2]
        if child < 0 or len(contour) < 45 or cv2.contourArea(contour) < 180:
            continue
        try:
            points = np.vstack([contour, contours[child]])[:, 0] + [left, top]
            fit = fit_rim(points, color, raster=True)
        except Reobserve:
            continue
        found.append(fit)
    if not found or any(
        k != found[0][1] or np.linalg.norm(xy - found[0][0]) > 0.008
        for xy, k, _ in found
    ):
        raise Reobserve("missing or conflicting RGB rim")
    return found[0]


def table_target(rgb, ob, placed, *, bottom=None):
    from hybrid.vision import Reobserve

    _, y, w, rows = cv2.boundingRect(ob.mask.view(np.uint8))
    if rows >= 0.78 * w:
        xy, level, h = silhouette_rim(rgb, ob.mask, ob.color, bottom or y + rows)
    else:
        xy, level, h = rim_from_rgb(rgb, ob.mask, ob.color)
    if xy[1] < L.SPAWN_Y_MIN:
        if any(np.linalg.norm(xy - SLOTS[s]) < 0.04 for s in placed.get(ob.color, ())):
            return None
        raise Reobserve("unconfirmed basket object")
    uv = project_point(*xy, L.TABLE_Z + h)
    return DetectedTarget(
        ob.uid, ob.color, KINDS[ob.color], ob.mask, *uv, *xy, h, level, ob.uid
    )


def silhouette_rim(front, mask, color, bottom):
    """Fit the back arc of the lip and cross-check height using the visible base.

    The projected outer contour includes the walls. A fit to the entire contour
    pulls the centre towards the base. The mask only proposes upper edge pixels.
    """
    from hybrid.vision import Reobserve

    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    cup = KINDS[color] == "cup"
    radius = 0.033 if cup else L.BOWL_RADIUS
    if (
        w < 20
        or min(x, y, 640 - x - w, 480 - bottom) < 3
        or h < 0.78 * w
        or (cup and not 0.9 < h / w < 2.1)
        or (not cup and h > 1.1 * w)
    ):
        raise Reobserve("invalid silhouette")
    u = np.arange(x + w // 8, x + w - w // 8)
    band = mask[y : y + h, u]
    if not band.any(0).all():
        raise Reobserve("incomplete lip")
    v = band.argmax(0) + y
    roi = front[y - 3 : y + h + 3, x : x + w]
    grad = cv2.Sobel(cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY), cv2.CV_32F, 0, 1)
    edges = abs(grad[v[:, None] - y + 3 + np.arange(-2, 3), u[:, None] - x]).max(1)
    if (edges > 18).mean() < 0.80 or np.ptp(v) < 2:
        raise Reobserve("unsupported RGB arc")
    fits = []
    for level in range(1 if cup else 4):
        height = (0.097 if cup else 0.054) + level * L.BOWL_STACK_STEP
        z = L.TABLE_Z + height
        points = VIEW.inverse(np.c_[u, v - 0.5], z)[:, :2]
        center = VIEW.inverse([x + w / 2, y - 0.5], z)[0, :2] + [0, radius]
        for _ in range(4):
            delta = points - center
            norm = np.linalg.norm(delta, axis=1)
            if norm.min() < 1e-6:
                raise Reobserve("degenerate lip")
            center += np.linalg.lstsq(delta / norm[:, None], norm - radius, rcond=None)[
                0
            ]
        residual = np.linalg.norm(points - center, axis=1) - radius
        # Approximate footprint of a tapered base. Do not infer height from
        # mask count: nested bowls can be obscured or merged by segmentation.
        floor = VIEW.project(
            [center[0], center[1] + (0.031 if cup else 0.038), L.TABLE_Z]
        )
        if abs(floor[1] - bottom) > 4 or np.sqrt(np.mean(residual**2)) > 0.002:
            continue
        a = np.arange(48) * np.pi / 24
        ring = VIEW.project(
            np.column_stack(
                [
                    center[0] + radius * np.cos(a),
                    center[1] + radius * np.sin(a),
                    np.full_like(a, z),
                ]
            )
        )
        if not 0.78 < np.ptp(ring[:, 0]) / w < 1.1:
            continue
        xx, yy = np.rint(ring).astype(int).T
        if np.any((xx < 0) | (xx >= 640) | (yy < 0) | (yy >= 480)):
            continue
        if (
            cv2.dilate(mask.view(np.uint8), np.ones((5, 5), np.uint8))[yy, xx].mean()
            < 0.9
        ):
            continue
        fits.append((center, level, height))
    if len(fits) != 1:
        raise Reobserve("arc and base disagree")
    return fits[0]


def bowl_consensus(rgb, matches):
    """Resolve only near-identical cross-prompt masks with independent RGB support."""
    if len(matches) > 32:
        from hybrid.vision import Reobserve

        raise Reobserve("too many SAM proposals")
    drop = set()
    bowls = [
        (i, c, s, m, int(m.sum()))
        for i, (c, s, m) in enumerate(matches)
        if c in ("black", "gray")
    ]
    for k, (i, c, s, m, area) in enumerate(bowls):
        for j, b, t, n, size in bowls[:k]:
            if (
                c == b
                or min(area, size) < 0.95 * max(area, size)
                or abs(s - t) < 0.15
                or max(s, t) < 0.7
            ):
                continue
            intersection = m & n
            count = int(intersection.sum())
            if count < 0.95 * (area + size - count):
                continue
            color = c if s > t else b
            luma = cv2.cvtColor(rgb[intersection].reshape(-1, 1, 3), cv2.COLOR_RGB2GRAY)
            if (color == "black" and np.percentile(luma, 75) <= 90) or (
                color == "gray" and np.percentile(luma, 25) >= 100
            ):
                drop.add(j if s > t else i)
    return [v for i, v in enumerate(matches) if i not in drop]


def check_coverage(rgb, candidates):
    """Veto unexplained outlines on the source table. Never synthesize detections."""
    from hybrid.vision import Reobserve

    # The table starts at row 284 on the floor plane. Ignore basket fronts
    # and test the visible lower silhouettes over the full spawn width.
    roi = np.s_[278:383, 70:570]
    gray = cv2.cvtColor(rgb[roi], cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 18, 46)
    seen = np.zeros_like(edges)
    for c in candidates:
        seen |= c.mask[roi].view(np.uint8)
    edges[cv2.dilate(seen, np.ones((9, 9), np.uint8)) > 0] = 0
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    stats = cv2.connectedComponentsWithStats(edges)[2][1:]
    if any(w >= 18 and h >= 18 and n >= 110 for _, _, w, h, n in stats):
        raise Reobserve("unexplained RGB outline on table")


def check_arm(q):
    """Require a clear table view before a new reservation, not during manipulation."""
    from itertools import product
    from hybrid.motion import envelope
    from hybrid.vision import Reobserve

    points, radii, _ = envelope(q)
    corners = points[0, :, None] + radii[:, None, None] * np.array(
        list(product((-1, 1), repeat=3))
    )
    top = VIEW.project([7, L.SPAWN_Y_MIN, L.TABLE_Z + 0.16])[1]
    if VIEW.project(corners)[..., 1].max() >= top:
        raise Reobserve("arm overlaps source view")
