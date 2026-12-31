"""Shorter checked transfers for the Adv45 diagnostic."""

from dataclasses import replace
import numpy as np
from hybrid.motion import fk, clear, blend, ik, Blocked, STEP
from camera.adv45 import check_arm
from hybrid.vision import Reobserve


def height(q, offset):
    p, r, _ = fk(q)
    return p[:, -1, 2] + offset * r[:, 2, 2]


def length(path):
    return np.max(abs(np.diff(path, axis=0)), axis=1).sum()


def carry_obstacles(transit, item):
    """Only the picked item leaves the scene. Keep lower bowls and prior slots."""
    from color16.layout import L

    boxes = []
    for box in transit:
        if box.tag != item.uid:
            boxes.append(box)
        elif item.est_level:
            h = box.half[2] - L.BOWL_STACK_STEP / 2
            boxes.append(
                replace(
                    box,
                    center=(*box.center[:2], L.TABLE_Z + h),
                    half=(*box.half[:2], h),
                )
            )
    return tuple(boxes)


def carry_reserve(boxes):
    """Planning-only headroom for measured dynamic tracking error, in metres."""
    return tuple(
        replace(
            b,
            center=(*b.center[:2], b.center[2] + 0.0105),
            half=(b.half[0] + 0.035, b.half[1] + 0.035, b.half[2] + 0.0105),
        )
        for b in boxes
    )


def basket_reserve(boxes):
    """Add vertical tracking room above the bowl basket, keeping its base."""
    return tuple(
        replace(
            b,
            center=(*b.center[:2], b.center[2] + 0.0035),
            half=(*b.half[:2], b.half[2] + 0.0035),
        )
        if b.tag == "green"
        else b
        for b in boxes
    )


def carry_curve(u, v, offset, yaw, rise):
    """Fit one smooth joint curve through a level wrist above the chord."""
    mid = (u + v) / 2
    n, r, _ = fk(np.array([u, mid, v]))
    tip = n[:, -1] + offset * r[:, :, 2]
    point = (tip[0] + tip[2]) / 2
    point[2] = tip[1, 2] + rise
    delta = ik(mid, point, yaw, offset, reserve=True) - mid
    # Bound the derivative along the whole quadratic before resampling.
    count = max(1, int(np.ceil(np.max(abs(v - u) + 4 * abs(delta)) / (STEP / 2))))
    s = np.linspace(0, 1, count + 1)[:, None]
    return u + (v - u) * s + 4 * s * (1 - s) * delta


def guarded_carry(plan, corridor):
    lift, carry, lower = plan.legs[3:6]
    boxes = carry_reserve(corridor)
    # A tall neighbour may still occupy the padded corridor at full lift.
    # Extend only the blocked endpoint, checking the vertical motion itself.
    end_high = carry.path[-1]
    for source in (True, False):
        knot = lift.path[-1] if source else end_high
        if clear(knot, boxes, carry.load):
            continue
        n, r, _ = fk(knot)
        tip = n[0, -1] + plan.offset * r[0, :, 2]
        for dz in (0.012, 0.024, 0.036, 0.048):
            goal = ik(knot, tip + [0, 0, dz], plan.yaw, plan.offset, reserve=True)
            extension = blend(knot, goal)
            if not clear(extension, corridor, carry.load):
                break
            if clear(goal, boxes, carry.load):
                if source:
                    lift = replace(lift, path=np.vstack([lift.path, extension[1:]]))
                else:
                    end_high = goal
                    lower = replace(
                        lower, path=np.vstack([extension[-2::-1], lower.path])
                    )
                break
    left = (
        height(lift.path, plan.offset) - height(plan.legs[2].path[-1], plan.offset)[0]
    )
    right = (
        height(lower.path, plan.offset) - height(plan.legs[6].path[-1], plan.offset)[0]
    )

    # Keep an unobstructed end low even if the other end needs full height.
    def usable(path, heights):
        indices = []
        for h in (0.068, 0.080, 0.092, 0.104, 0.116, 0.128, 0.14):
            eligible = np.flatnonzero(heights >= h)
            if len(eligible):
                indices.append(int(eligible[0]))
        indices.append(len(path) - 1)
        for idx in dict.fromkeys(indices):
            if clear(path[idx], boxes, carry.load):
                yield idx

    descent = np.vstack([lower.path[::-1], end_high])
    starts = usable(lift.path, left)
    ends = usable(descent, np.r_[right[::-1], np.inf])
    i, k = next(starts, None), next(ends, None)
    while i is not None and k is not None:
        j = len(lower.path) - k
        start, end = lift.path[i], descent[k]
        for rise in (None, 0.0, 0.035, 0.070):
            try:
                path = (
                    blend(start, end)
                    if rise is None
                    else carry_curve(start, end, plan.offset, plan.yaw, rise)
                )
            except Blocked:
                continue
            if clear(path, boxes, carry.load):
                return (
                    replace(lift, path=lift.path[: i + 1]),
                    replace(carry, path=path),
                    replace(lower, path=lower.path[j:]),
                )
        pair = next(starts, i), next(ends, k)
        if pair == (i, k):
            break
        i, k = pair
    if clear(carry.path, boxes, carry.load):
        return plan.legs[3:6]
    raise Blocked("insufficient dynamic carry clearance")


def shorten(plan, q, transit, outbound, *, corridor=None):
    approach, align, close, lift, carry, lower, release, retreat = plan.legs
    if corridor is None:
        corridor = plan.boxes
    h = height(align.path, plan.offset)
    # Recheck the whole transit, including the reserved source and destination.
    old = length(approach.path) + length(align.path)
    for k in np.where(h >= h[-1] + 0.056)[0][::-1]:
        path = blend(q, align.path[k])
        if length(path) + length(align.path[k:]) < old and clear(path, transit):
            approach = replace(approach, path=path)
            align = replace(align, path=align.path[k + 1 :])
            break

    h = height(retreat.path, plan.offset)
    for k in np.where(h >= height(release.path[-1], plan.offset)[0] + 0.075)[0]:
        end = retreat.path[k]
        try:
            check_arm(end)
        except Reobserve:
            continue
        if clear(end, outbound):
            retreat = replace(retreat, path=retreat.path[: k + 1])
            break
    if carry.load is not None and carry.load.compact:
        lift, carry, lower = guarded_carry(plan, corridor)
    else:
        # A direct carry may overlap the approach or withdrawal. Check the payload
        # against every other object. Never depart/enter below the local lip.
        left = height(lift.path, plan.offset) - height(close.path[-1], plan.offset)[0]
        right = (
            height(lower.path, plan.offset) - height(release.path[-1], plan.offset)[0]
        )
        old = length(lift.path) + length(carry.path) + length(lower.path)
        for clearance in (0.068, 0.092, 0.116, 0.14):
            a = np.flatnonzero(left >= clearance)
            b = np.flatnonzero(right >= clearance)
            if not len(a) or not len(b):
                continue
            i, j = a[0], b[-1]
            path = blend(lift.path[i], lower.path[j])
            if (
                length(lift.path[: i + 1]) + length(path) + length(lower.path[j:])
                >= old
            ):
                continue
            if not clear(np.vstack([lift.path[i], path]), corridor, carry.load):
                continue
            lift = replace(lift, path=lift.path[: i + 1])
            carry = replace(carry, path=path)
            lower = replace(lower, path=lower.path[j + 1 :])
            break
    return replace(
        plan, legs=(approach, align, close, lift, carry, lower, release, retreat)
    )


def cup_supported(target):
    """Fixed upright V1 source profile, veto an inconsistent RGB silhouette."""
    import cv2
    from itertools import product
    from camera import ADV45
    from camera.adv45 import VIEW
    from color16.layout import L

    if (
        target.profile != ADV45
        or target.kind != "cup"
        or not target.track_id
        or target.uid != target.track_id
    ):
        return False
    x, y, w, h = cv2.boundingRect(target.mask.view(np.uint8))
    if min(x, y, 640 - x - w, 480 - y - h) < 3 or w < 20 or h < 25:
        return False
    box = np.array([target.est_x, target.est_y, L.TABLE_Z + 0.0485])
    corners = np.array(list(product((-1, 1), repeat=3))) * np.r_[L.CUP_HALF, 0.0485]
    uv = VIEW.project(box + corners)
    bounds = np.maximum(uv.min(0) - [x, y], [x + w - 1, y + h - 1] - uv.max(0))
    return bool((bounds <= 0).all())
