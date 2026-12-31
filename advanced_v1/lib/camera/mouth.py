"""Adv 45° rim guides from calibrated tabletop RGB estimates, in native pixels."""

import cv2
import numpy as np

from color16.layout import L
from .adv45 import VIEW

# Matches the 24 approach directions used by contact_candidates.
ANGLE = np.arange(192) * (2 * np.pi / 192)
UNIT = np.column_stack((-np.sin(ANGLE), np.cos(ANGLE), np.zeros_like(ANGLE)))
GOLD = (255, 201, 36)
GREEN = (103, 255, 86)
DARK = (32, 28, 37)


def center(target):
    h = 0.097 if target.kind == "cup" else 0.054 + target.est_level * L.BOWL_STACK_STEP
    return (float(target.est_x), float(target.est_y), float(L.TABLE_Z + h))


def project(xyz, cup):
    from hybrid.vision import Reobserve

    xyz = np.asarray(xyz, float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise Reobserve("invalid mouth center")
    heights = [0.097] if cup else 0.054 + np.arange(4) * L.BOWL_STACK_STEP
    if not np.isclose(xyz[2] - L.TABLE_Z, heights, atol=1e-5, rtol=0).any():
        raise Reobserve("invalid mouth height")
    uv = VIEW.project(xyz + UNIT * (0.033 if cup else L.BOWL_RADIUS))
    if np.any((uv < 3) | (uv > [636, 476])):
        raise Reobserve("clipped mouth")
    return uv


def evidence(rgb, mask, uv):
    """Test mask proximity and contrast along the normal to each projected edge."""
    xy = np.rint(uv).astype(int)
    x0, y0 = xy.min(0) - 3
    x1, y1 = xy.max(0) + 4
    region = np.s_[y0:y1, x0:x1]
    x, y = (xy - [x0, y0]).T
    near = cv2.dilate(mask[region].view(np.uint8), np.ones((5, 5), np.uint8))[
        y, x
    ].astype(bool)
    gray = cv2.cvtColor(rgb[region], cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    normal = uv - uv.mean(0)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    probe = np.rint(
        uv[:, None, :] + normal[:, None, :] * np.arange(-2, 3)[None, :, None]
    ).astype(int)
    u, v = np.moveaxis(probe - [x0, y0], -1, 0)
    contrast = np.abs(
        dx[v, u] * normal[:, 0, None] + dy[v, u] * normal[:, 1, None]
    ).max(1)
    return near, near & (contrast >= 20)


def stroke(out, points, flags, color, width):
    """Draw sub-pixel arcs without joining opposite sides of a missing sector."""
    active = flags & np.roll(flags, -1)
    if not active.any():
        return
    xy = np.rint(points * 16).astype(np.int32)
    if active.all():
        cv2.polylines(out, [xy], True, color, width, cv2.LINE_AA, 4)
        return
    start = int(np.flatnonzero(~active)[0]) + 1
    order = (start + np.arange(len(active) + 1)) % len(active)
    cuts = np.flatnonzero(~active[order[:-1]]) + 1
    runs = [xy[part] for part in np.split(order, cuts) if len(part) > 1]
    if runs:
        cv2.polylines(out, runs, False, color, width, cv2.LINE_AA, 4)


def draw(out, rgb, mask, xyz, cup, arcs=()):
    from hybrid.vision import Reobserve

    uv = project(xyz, cup)
    near, edge = evidence(rgb, mask, uv)
    if near.mean() < 0.80 or edge.mean() < 0.35:
        raise Reobserve("mouth missing from current RGB")
    stroke(out, uv, near, DARK, 3)
    stroke(out, uv, near, GOLD, 1)
    if arcs:
        # Inset marks show local RGB-supported candidates, not completed paths.
        sectors = ((np.arange(len(uv)) + 4) // 8) % 24
        good = edge & np.isin(sectors, arcs)
        inner = uv.mean(0) + (uv - uv.mean(0)) * (0.79 if cup else 0.88)
        stroke(out, inner, good, DARK, 2)
        stroke(out, inner, good, GREEN, 1)
    return near, edge
