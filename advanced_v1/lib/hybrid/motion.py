"""Offline joint-space paths for the V1 simulator. No actuator or scene API."""

from dataclasses import dataclass
import cv2
import numpy as np
from color16.layout import BINS, L
from color16.safety_control import build_pure_rgb_obstacles
from scripts.sadp.audit_dp_sadp_offline import _BASE, _BASE_R, _DH

LIMITS = np.array(
    [
        [-2.89, 2.89],
        [-1.76, 1.76],
        [-2.89, 2.89],
        [-3.07, -0.07],
        [-2.89, 2.89],
        [-0.017, 3.75],
        [-2.89, 2.89],
    ]
)
HOME = np.array([0, -0.4, 0, -2.3, 0, 1.9, np.pi / 4])
MOUNT = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)
STEP = 0.032


class Blocked(ValueError):
    pass


_A, _D, _ALPHA = np.asarray(_DH).T
_CA, _SA = np.cos(_ALPHA), np.sin(_ALPHA)
_LINKS = [
    (0, 9, 0.082),
    (2, 8, 0.074),
    (3, 3, 0.062),
    (4, 10, 0.067),
    (6, 3, 0.064),
    (7, 3, 0.052),
]
_T = tuple(np.linspace(0, 1, count + 1)[None, :, None] for _, count, _ in _LINKS)
_PALM = np.linspace(-0.088, 0.088, 7)[None, :, None]
_FINGERS = np.array(
    [
        (along, sign * across)
        for sign in (-1, 1)
        for along in (0.06, 0.08, 0.098)
        for across in (0.012, 0.038)
    ]
)


def fk(q):
    q = np.atleast_2d(q)
    if q.shape[1] != 7 or not np.isfinite(q).all():
        raise Blocked("invalid state")
    tf = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    tf[:, :3, :3], tf[:, :3, 3] = _BASE_R, _BASE
    nodes = [tf[:, :3, 3]]
    axes = []
    # Same modified DH matrices, constructed together for every joint and sample.
    ct, st = np.cos(q), np.sin(q)
    mat = np.zeros((len(q), 7, 4, 4))
    mat[:, :, 0, 0], mat[:, :, 0, 1], mat[:, :, 0, 3] = ct, -st, _A
    mat[:, :, 1, 0], mat[:, :, 1, 1], mat[:, :, 1, 2], mat[:, :, 1, 3] = (
        st * _CA,
        ct * _CA,
        -_SA,
        -_SA * _D,
    )
    mat[:, :, 2, 0], mat[:, :, 2, 1], mat[:, :, 2, 2], mat[:, :, 2, 3] = (
        st * _SA,
        ct * _SA,
        _CA,
        _CA * _D,
    )
    mat[:, :, 3, 3] = 1.0
    for j in range(7):
        tf = tf @ mat[:, j]
        nodes.append(tf[:, :3, 3])
        axes.append(tf[:, :3, 2])
    nodes.append(nodes[-1] + 0.107 * axes[-1])
    return np.stack(nodes, 1), tf[:, :3, :3] @ MOUNT, np.stack(axes, 1)


def ik(q, point, yaw, offset, *, reserve=False):
    """Damped IK, top-down at a fixed RGB waypoint. No object pose feedback."""
    q = np.array(q, float)
    limits = LIMITS + [STEP + 0.002, -STEP - 0.002] if reserve else LIMITS
    rot = np.array(
        [[np.cos(yaw), np.sin(yaw), 0], [np.sin(yaw), -np.cos(yaw), 0], [0, 0, -1]]
    )
    for _ in range(48):
        nodes, r, axes = fk(q)
        tip = nodes[0, -1] + offset * r[0, :, 2]
        dr = cv2.Rodrigues(rot @ r[0].T)[0].ravel()
        dp = point - tip
        if np.linalg.norm(dp) < 0.001 and np.linalg.norm(dr) < 0.015:
            return q
        j = np.column_stack((np.cross(axes[0], tip - nodes[0, 1:8]), 0.25 * axes[0])).T
        residual = np.r_[dp, 0.25 * dr]
        damping = 0.0004 * np.eye(6)
        delta = j.T @ np.linalg.solve(j @ j.T + damping, residual)
        if reserve:
            # Once a joint reaches a bound, redistribute the residual to
            # free axes. Clipping the same wrist update repeatedly can stall.
            for _ in range(7):
                stuck = ((q <= limits[:, 0] + 1e-8) & (delta < 0)) | (
                    (q >= limits[:, 1] - 1e-8) & (delta > 0)
                )
                if not stuck.any():
                    break
                j[:, stuck] = 0
                delta = j.T @ np.linalg.solve(j @ j.T + damping, residual)
        q = np.clip(q + delta / max(1, abs(delta).max() / 0.2), *limits.T)
    raise Blocked("unreachable wrist pose")


@dataclass(frozen=True)
class Box:
    center: tuple
    half: tuple
    tag: str
    cylinder: bool = False
    upright_cup: bool = False


def scene_boxes(
    targets, placed, active=None, slot=None, uncertainty=0.012, *, compact=False
):
    if not np.isfinite(uncertainty) or uncertainty < 0:
        raise Blocked("invalid uncertainty")
    boxes = []
    cup_ids = set()
    targets = tuple(targets)
    if compact:
        from camera.compact import cup_supported

        cup_ids = {t.uid for t in targets if t.kind == "cup" and cup_supported(t)}
    bowl_ids = {t.uid for t in targets if t.kind == "bowl"}
    for o in build_pure_rgb_obstacles(
        targets, active_uid=active, placed=placed, active_slot=slot
    ):
        h = (o.top_z + uncertainty - L.TABLE_Z) / 2
        radius = o.radius + uncertainty
        half = (radius, radius, h)
        cylinder = o.tag in bowl_ids
        if compact:
            if o.tag in cup_ids:
                half = (L.CUP_HALF[0] + uncertainty, L.CUP_HALF[1] + uncertainty, h)
            elif o.tag.startswith("placed_slot/"):
                half = (radius, 0.060 + uncertainty, h)
            elif o.tag in ("placed_gray", "placed_black"):
                cylinder = True
            elif o.tag in {t.uid for t in targets if t.kind == "cup"}:
                half = (0.060 + uncertainty, 0.060 + uncertainty, h)
        boxes.append(
            Box((o.x, o.y, L.TABLE_Z + h), half, o.tag, cylinder, o.tag in cup_ids)
        )
    for tag, (x, y, w, d) in BINS.items():
        z = L.TABLE_Z + 0.025
        for s in (-1, 1):
            boxes.append(
                Box((x + s * (w / 2 - 0.004), y, z), (0.004, d / 2, 0.025), tag)
            )
            boxes.append(
                Box((x, y + s * (d / 2 - 0.004), z), (w / 2, 0.004, 0.025), tag)
            )
    return boxes


@dataclass(frozen=True)
class Load:
    cup: bool
    side: int  # sign of the object centre along hand Y
    half_x: float = 0.056
    yaw: float = 0.0
    tapered: bool = False
    compact: bool = False


# Heights from the base and conservative outer radii, in metres. Contains
# V1 floor, convex wall sections and the visual shell, plus 2 mm radially.
BOWL_Z = np.array([0, 4, 8, 18, 28, 35, 51, 55]) / 1000
BOWL_R = np.array([42, 47, 49.5, 55, 59.3, 62, 64, 64]) / 1000


def bowl_overlap(payload, radial, center, half, cylinder):
    """Bound the tilted bowl section that can reach the obstacle top."""
    mid = BOWL_Z[-1] / 2
    # radial encloses the largest ring plus axis drift at either end.
    drift = np.maximum(radial - BOWL_R[-1], 0)
    sine = drift / mid
    cosine = np.sqrt(1 - sine**2)
    bottom = payload[:, 2] - mid * cosine
    highest = (center[2] + half[2] - bottom + BOWL_R[-1] * sine) / cosine
    reach = np.interp(highest, BOWL_Z, BOWL_R) + drift
    delta = np.abs(payload[:, :2] - center[:2])
    if cylinder:
        reach += half[0]
    else:
        delta = np.maximum(delta - half[:2], 0)
    return (highest >= -1e-9) & (np.hypot(*delta.T) <= reach + 1e-9)


def envelope(q, load=None):
    return _envelope(q, load)[:3]


def _envelope(q, load=None):
    """Overlapping sphere samples along links, palm, fingers and carried volume."""
    n, r, _ = fk(q)
    palm = n[:, -1]
    y, z = r[:, :, 1], r[:, :, 2]
    pts = []
    radii = []
    for (i, count, radius), t in zip(_LINKS, _T, strict=True):
        pts.append(n[:, i, None] * (1 - t) + n[:, i + 1, None] * t)
        radii.extend([radius] * (count + 1))
    pts.append((palm + 0.025 * z)[:, None] + _PALM * y[:, None])
    radii.extend([0.034] * 7)
    pts.append(
        palm[:, None]
        + _FINGERS[None, :, 0:1] * z[:, None]
        + _FINGERS[None, :, 1:2] * y[:, None]
    )
    radii.extend([0.018] * 12)
    radial = None
    if load is not None:
        if load.side not in (-1, 1):
            raise Blocked("unknown load orientation")
        offset, lip, radius, height = (
            (0.081, 0.033, 0.056, 0.097) if load.cup else (0.087, 0.057, 0.064, 0.054)
        )
        if load.cup and load.compact:
            # A 60 mm disk covers the static handle, including turns.
            radius = 0.060
        if load.tapered:
            if load.cup:
                raise Blocked("bowl profile on cup")
            height = BOWL_Z[-1]
        center = palm + (offset + height / 2) * z + load.side * lip * y
        if (z[:, 2] > -np.cos(np.deg2rad(10))).any():
            raise Blocked("excessive carry tilt")
        radial = radius + height / 2 * np.linalg.norm(z[:, :2], axis=1)
        # Conservative world AABB for a tilted cylinder, including the handle.
        extent = abs(z) * height / 2 + radius * np.sqrt(np.maximum(0, 1 - z * z))
        if load.cup:
            if not 0.041 <= load.half_x <= radius or not np.isfinite(load.yaw):
                raise Blocked("invalid cup envelope")
            if load.compact and load.half_x == L.CUP_HALF[0]:
                ca, sa = np.cos(load.yaw), np.sin(load.yaw)
                rotate = np.array([[ca, sa, 0], [sa, -ca, 0], [0, 0, -1]])
                prism = abs(r @ rotate) @ np.r_[L.CUP_HALF, height / 2]
                extent = np.minimum(extent, prism)
            elif load.half_x < 0.056:
                # Rotate the RGB-bounded prism with the wrist. Intersect its
                # X bound with the original tilted-cylinder bound.
                ca, sa = np.cos(load.yaw), np.sin(load.yaw)
                ax = abs(ca * r[:, 0, 0] + sa * r[:, 0, 1])
                ay = abs(sa * r[:, 0, 0] - ca * r[:, 0, 1])
                limit = load.half_x * ax + radius * ay + abs(z[:, 0]) * height / 2
                extent[:, 0] = np.minimum(extent[:, 0], limit)
        pts.append(center[:, None])
        radii.append(0.0)
    else:
        extent = None
    return np.concatenate(pts, axis=1), np.array(radii), extent, radial


def source_cup_overlap(payload, extent, center, half):
    """Narrow phase for a compact load against an upright V1 source cup.

    Keep the original vertical bounds and uncertainty. In plan view the
    round body and the positive-X/Y handle do not fill the bounding box.
    """
    pad = half[0] - L.CUP_HALF[0]
    if pad < 0 or not np.isclose(half[1], L.CUP_HALF[1] + pad):
        raise Blocked("invalid upright cup")
    delta = payload[:, :2] - center[:2]
    reach = extent[:, :2] + pad
    closest = np.maximum(0, abs(delta) - reach)
    body = np.sum(closest**2, axis=1) <= 0.038**2
    # Static handle hull with the same yaw range as the V1 footprint.
    handle = ((delta + reach >= [0.008, 0.018]) & (delta - reach <= L.CUP_HALF)).all(1)
    return body | handle


def clear(path, boxes, load=None):
    path = np.atleast_2d(path)
    if (
        not len(path)
        or not np.isfinite(path).all()
        or (path < LIMITS[:, 0]).any()
        or (path > LIMITS[:, 1]).any()
    ):
        return False
    # Subdivide every commanded inter-sample gap, including sparse boundary checks.
    if len(path) > 1:
        steps = np.maximum(
            1, np.ceil(abs(np.diff(path, axis=0)).max(1) / 0.016).astype(int)
        )
        idx = np.repeat(np.arange(len(steps)), steps)
        u = (np.arange(len(idx)) - np.repeat(steps.cumsum() - steps, steps)) / steps[
            idx
        ]
        path = np.vstack(
            [path[idx] + np.diff(path, axis=0)[idx] * u[:, None], path[-1]]
        )
    try:
        points, radii, extent, radial = _envelope(path, load)
    except Blocked:
        return False
    if extent is not None:
        payload = points[:, -1]
        if (payload[:, 2] - extent[:, 2] < L.TABLE_Z - 0.001).any():
            return False
        points, radii = points[:, :-1], radii[:-1]
        d = np.maximum(0, abs(points[:, :28] - payload[:, None]) - extent[:, None])
        if (np.einsum("ijk,ijk->ij", d, d) <= radii[:28] ** 2).any():
            return False
    # Nonadjacent wrist/hand vs upper arm and pedestal.
    for i in (0, 4, 9, 14, 18):
        d = points[:, 35:] - points[:, i, None]
        if (np.einsum("ijk,ijk->ij", d, d) < (radii[i] + radii[35:]) ** 2).any():
            return False
    if (points[:, 10:, 2] - radii[10:] < L.TABLE_Z + 0.001).any():
        return False
    # Broad phase for arm spheres only. Payload still uses every time sample.
    boxes = tuple(boxes)
    if not boxes:
        return True
    top = max(b.center[2] + b.half[2] for b in boxes)
    sample, sphere = np.nonzero(points[:, :, 2] - radii <= top + 1e-10)
    arm = points[sample, sphere]
    reach_arm = radii[sphere]
    if len(arm):
        lower = (arm - reach_arm[:, None]).min(0) - 1e-10
        upper = (arm + reach_arm[:, None]).max(0) + 1e-10
    for box in boxes:
        center, half = np.array(box.center), np.array(box.half)
        if not np.isfinite([center, half]).all() or (half <= 0).any():
            raise Blocked("invalid obstacle")
        if box.cylinder and half[0] != half[1]:
            raise Blocked("noncircular cylinder")
        if extent is not None:
            d = abs(payload - center) - extent
            if load.tapered:
                near = (d <= half).all(1)
                if (
                    near.any()
                    and bowl_overlap(
                        payload[near], radial[near], center, half, box.cylinder
                    ).any()
                ):
                    return False
            elif box.cylinder:
                # Closest point of the carried AABB to the vertical bowl axis.
                dx, dy = np.maximum(d[:, :2], 0).T
                # The upright payload is also enclosed by a tilted cylinder.
                # Its swept horizontal radius includes tilt of the half-height.
                reach = half[0] + radial
                distance2 = np.sum((payload[:, :2] - center[:2]) ** 2, axis=1)
                if (
                    (d[:, 2] <= half[2])
                    & (dx**2 + dy**2 <= half[0] ** 2)
                    & (distance2 <= reach**2)
                ).any():
                    return False
            elif box.upright_cup and load.compact and load.cup:
                near = (d <= half).all(1)
                if (
                    near.any()
                    and source_cup_overlap(
                        payload[near], extent[near], center, half
                    ).any()
                ):
                    return False
            elif (d <= half).all(1).any():
                return False
        if (
            not len(arm)
            or (center + half < lower).any()
            or (center - half > upper).any()
        ):
            continue
        if box.cylinder:
            dx, dy, dz = (arm - center).T
            lateral = np.maximum(0, np.hypot(dx, dy) - half[0])
            vertical = np.maximum(0, abs(dz) - half[2])
            if (lateral**2 + vertical**2 <= reach_arm**2).any():
                return False
            continue
        delta = np.maximum(0, abs(arm - center) - half)
        if (np.einsum("ij,ij->i", delta, delta) <= reach_arm**2).any():
            return False
    return True


def blend(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if not np.isfinite([a, b]).all() or np.max(abs(a - b)) > 6:
        raise Blocked("invalid endpoints")
    t = np.linspace(0, 1, 1 + max(1, int(np.ceil(1.875 * max(abs(b - a)) / STEP))))[
        :, None
    ]
    return a + (b - a) * (t**3 * (10 + t * (-15 + 6 * t)))


def route(a, b, boxes, load=None):
    direct = blend(a, b)
    if clear(direct, boxes, load):
        return direct
    # Deterministic shoulder lift or lateral elbow detour, always recheck both legs.
    raise_arm = np.array([0, -0.32, 0, 0, 0, -0.32, 0])
    path = np.vstack(
        [
            blend(a, a + raise_arm),
            blend(a + raise_arm, b + raise_arm)[1:],
            blend(b + raise_arm, b)[1:],
        ]
    )
    if clear(path, boxes, load):
        return path
    for j, delta in [(0, 0.35), (0, -0.35), (2, -0.42), (2, 0.42)]:
        mid = (np.asarray(a) + b) / 2
        mid[j] += delta
        path = np.vstack([blend(a, mid), blend(mid, b)[1:]])
        if clear(path, boxes, load):
            return path
    raise Blocked("no validated route")
