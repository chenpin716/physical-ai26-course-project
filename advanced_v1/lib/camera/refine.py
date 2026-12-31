"""Reconcile full and overlapping SAM views of one stationary Adv RGB frame."""

import cv2
import numpy as np
from hybrid.vision import Reobserve
from .bowl_tiles import WINDOWS


def overlap(a, b):
    shared = cv2.countNonZero((a & b).view(np.uint8))
    return shared / (
        cv2.countNonZero(a.view(np.uint8)) + cv2.countNonZero(b.view(np.uint8)) - shared
    )


def consensus(rgb, group):
    """Resolve a color tie only with three conforming views and clear brightness."""
    votes = []
    for view in (-1, *(w[0] for w in WINDOWS)):
        scores = {
            c: max((s for k, s, m, x in group if k == c and x == view), default=0)
            for c in ("black", "gray")
        }
        if max(scores.values()) < 0.7 or scores["black"] == scores["gray"]:
            raise Reobserve("bowl color lacks three-view support")
        votes.append(max(scores, key=scores.get))
    if len(set(votes)) != 1:
        raise Reobserve("inconsistent bowl colors")
    shared = np.logical_and.reduce([m for _, _, m, _ in group])
    if shared.sum() < 0.9 * max(m.sum() for _, _, m, _ in group):
        raise Reobserve("inconsistent bowl shapes")
    pixels = rgb[shared]
    y = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2GRAY)
    if votes[0] == "black" and np.median(y) < 80 and np.median(pixels.max(1)) < 95:
        return "black"
    if (
        votes[0] == "gray"
        and np.percentile(y, 25) > 100
        and np.median(pixels.max(1)) > 120
    ):
        return "gray"
    raise Reobserve("insufficient bowl color separation")


def verify_gray_stacks(rgb, bowls, uncertain, *, allow_obstacles=False):
    """Require independent edge, tone and calibrated stack evidence for one-query layers."""
    from color16.tracker import Candidate
    from hybrid.columns import exclusive, columns
    from .adv45 import silhouette_rim

    clean = exclusive([Candidate(c, m) for c, _, m in bowls])
    rects = [cv2.boundingRect(a.mask.view(np.uint8)) for a in clean]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 24, 62), np.ones((5, 5), np.uint8))
    blocked = set()
    for i in uncertain:
        x, y, w, h = rects[i]
        m = clean[i].mask
        tone = gray[m]
        pixels = rgb[m]
        edge = m & ~cv2.erode(m.view(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if (
            not 0.55 <= bowls[i][1] <= 1
            or not 50 <= w <= 72
            or not 400 <= m.sum() <= 3400
            or not edge.any()
            or (edges[edge] > 0).mean() < 0.75
            or np.percentile(tone, 25) < 85
            or not 105 <= np.median(tone) <= 180
            or np.percentile(tone, 75) > 195
            or np.percentile(np.ptp(pixels, axis=1), 80) > 75
        ):
            raise Reobserve("unconfirmed new bowl appearance")
        group = {
            j: clean[j]
            for j, (u, v, d, e) in enumerate(rects)
            if abs(u + d / 2 - x - w / 2) <= 0.20 * w
        }
        tops = columns(group, elevated=True)
        if len(tops) != 1 or len(group) < 2:
            raise Reobserve("unconfirmed new bowl")
        top, (bottom, count) = next(iter(tops.items()))
        _, level, _ = silhouette_rim(rgb, clean[top].mask, clean[top].color, bottom)
        if level + 1 != count:
            raise Reobserve("unconfirmed new bowl height")
        if bowls[i][1] < 0.60:
            # A weak interior band may only support occupancy. Preserve
            # the entire column and never offer its top as a grasp.
            if (
                not allow_obstacles
                or count < 3
                or i == top
                or y + h == bottom
                or any(
                    bowls[j][0] != "gray" or bowls[j][1] < 0.60 for j in group if j != i
                )
            ):
                raise Reobserve("unconfirmed new bowl appearance")
            blocked.add(top)
    return blocked


def merge(rgb, full, tiles, *, obstacle_only=None):
    """Preserve cups and require every prior bowl and new proposal to be explained."""
    if len(tiles) > 48:
        raise Reobserve("too many tile proposals")
    cups = [a for a in full if a[0] in ("white", "orange")]
    old = [(*a, -1) for a in full if a[0] in ("black", "gray")]
    groups = []
    for item in sorted(tiles, key=lambda row: -row[1]):
        nearby = [g for g in groups if overlap(g[0][2], item[2]) >= 0.70]
        if len(nearby) > 1:
            raise Reobserve("ambiguous tile assignment")
        if nearby:
            nearby[0].append(item)
        else:
            groups.append([item])
    for item in old:
        hits = [g for g in groups if overlap(g[0][2], item[2]) >= 0.65]
        if len(hits) != 1:
            raise Reobserve("unmatched full-frame bowl")
        if any(x == -1 and c == item[0] for c, _, _, x in hits[0]):
            raise Reobserve("collapsed full-frame bowls")
        hits[0].append(item)
    result = []
    uncertain = []
    for g in groups:
        labels = {c for c, s, m, x in g if c != "bowl"}
        if not labels:
            # V1 has only two bowl colors. A generic-only layer is provisional
            # until the entire column and its RGB brightness are verified.
            _, s, m, _ = max(g, key=lambda row: row[1])
            uncertain.append(len(result))
            result.append(("gray", s, m))
            continue
        if len(labels) > 1:
            color = consensus(rgb, g)
        else:
            color = next(iter(labels))
        specific = [item for item in g if item[0] == color and item[3] >= 0]
        if not specific:
            raise Reobserve("no colored tile support")
        c, s, m, _ = max(specific, key=lambda row: row[1])
        if not any(x == -1 for _, _, _, x in g):
            generic = [n for k, _, n, _ in g if k == "bowl"]
            if not any(overlap(m, n) >= 0.85 for n in generic):
                if c != "gray" or generic:
                    raise Reobserve("unconfirmed new bowl")
                uncertain.append(len(result))
            y = cv2.cvtColor(rgb[m].reshape(-1, 1, 3), cv2.COLOR_RGB2GRAY)
            if (c == "black" and np.median(y) >= 80) or (
                c == "gray" and np.median(y) <= 105
            ):
                raise Reobserve("unconfirmed new bowl color")
        result.append((c, s, m))
    if uncertain:
        blocked = verify_gray_stacks(
            rgb, result, uncertain, allow_obstacles=obstacle_only is not None
        )
        if obstacle_only is not None:
            obstacle_only.update(len(cups) + i for i in blocked)
    return cups + result
