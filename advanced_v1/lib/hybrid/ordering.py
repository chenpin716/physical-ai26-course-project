"""Color16 ordering for exposed tops and optional slot-aware travel costs."""

from functools import lru_cache
from math import hypot

import numpy as np
from color16.controller import Episode
from scripts.sadp.dp_planner import BitmaskDPPlanner, SceneObject


@lru_cache(maxsize=8)
def _layers(n):
    masks = np.arange(1 << n, dtype=np.int32)
    counts = np.fromiter(map(int.bit_count, range(1 << n)), dtype=np.int8)
    return tuple(masks[counts == k] for k in range(1, n + 1))


def _neighbors(scene, i, radius):
    # Conservative superset of all pairwise terms in BitmaskDPPlanner.step_cost.
    a = scene[i]
    return sum(
        1 << j
        for j, b in enumerate(scene)
        if i != j
        and (
            hypot(a.x - b.x, a.y - b.y) < radius
            or (
                b.height > a.height + 0.015
                and abs(a.x - b.x) < 0.075
                and abs(a.y - b.y) < 0.25
            )
        )
    )


def exposed_episode(items, *, heights=None):
    """Use observed top heights independently of source and destination indices."""
    items = tuple(items)
    n = len(items)
    if heights is not None and (
        set(heights) != {o.uid for o in items}
        or not all(np.isfinite(h) and h > 0 for h in heights.values())
        or any(o.level != 0 for o in items)
    ):
        raise ValueError("invalid exposed heights")
    if heights is None and (n < 9 or any(o.level != 0 for o in items)):
        return Episode(items)
    # Preserve controller validation without running its exponential search.
    ep = Episode(items, mode="fixed")
    items = sorted(items, key=lambda o: o.uid)
    scene = [
        SceneObject(
            o.uid,
            o.x,
            o.y,
            heights[o.uid]
            if heights is not None
            else (0.093 if o.kind == "cup" else 0.055),
        )
        for o in items
    ]
    geo = BitmaskDPPlanner()
    neighbors = [_neighbors(scene, i, geo.safe_radius) for i in range(n)]
    # Enforce highest exposed top first in each subset. The coordinator can
    # defer a blocked top while keeping its full obstacle in the scene.
    taller = [
        sum(1 << j for j, b in enumerate(scene) if b.height > a.height)
        if heights is not None
        else 0
        for a in scene
    ]
    dp = np.full(1 << n, np.inf)
    dp[0] = 0
    pick = np.full(1 << n, -1, np.int8)
    for layer in _layers(n):
        # Equal count + same nearby objects => same marginal cost. Evaluate the
        # original cost on one representative, but keep every distinct suffix.
        for i, near in enumerate(neighbors):
            bit = 1 << i
            active = layer[((layer & bit) != 0) & ((layer & taller[i]) == 0)]
            if not len(active):
                continue
            _, rep, inv = np.unique(
                active & near, return_index=True, return_inverse=True
            )
            costs = np.fromiter(
                (geo.step_cost(i, int(m), scene) for m in active[rep]), float
            )
            total = costs[inv] + dp[active ^ bit]
            # Sorted IDs and strict improvement preserve lexicographic ties.
            better = total < dp[active]
            dp[active[better]] = total[better]
            pick[active[better]] = i
    ep.queue.clear()
    mask = (1 << n) - 1
    while mask:
        i = int(pick[mask])
        if i < 0:
            raise ValueError("no finite DP path")
        ep.queue.append(items[i])
        mask ^= 1 << i
    return ep


def travel_queue(ep, targets, start_xy, weight=1.0):
    """Rank first picks by optimal remaining risk + XY travel via reserved slots.

    Compare all currently exposed tops. A blocked first pick is still an obstacle for
    every alternative. A live rescan replaces this forecast after each release.
    """
    from color16.layout import SLOTS

    if (
        not np.isfinite(weight)
        or weight < 0
        or np.shape(start_xy) != (2,)
        or not np.isfinite(start_xy).all()
    ):
        raise ValueError("invalid travel inputs")
    items = sorted(ep.queue, key=lambda o: o.uid)
    top = {o.uid: o.est_height for o in targets}
    if (
        set(top) != {o.uid for o in items}
        or len(top) != len(items)
        or not all(np.isfinite(h) and h > 0 for h in top.values())
    ):
        raise ValueError("inconsistent exposed tops")
    scene = [SceneObject(o.uid, o.x, o.y, top[o.uid]) for o in items]
    geo = BitmaskDPPlanner(height_priority_bonus=0.0)
    groups = {}
    for i, o in enumerate(items):
        groups[o.color] = groups.get(o.color, 0) | (1 << i)
    n = len(items)
    if not n:
        return []
    full = (1 << n) - 1
    count = np.fromiter(map(int.bit_count, range(full + 1)), dtype=np.int8)
    slot_id = {slot: i for i, slot in enumerate(SLOTS)}
    anchors = np.array(list(SLOTS.values()))
    source = np.array([(o.x, o.y) for o in items])
    distance = weight * np.linalg.norm(source[:, None] - anchors, axis=2)
    initial = weight * np.linalg.norm(source - start_xy, axis=1)
    near = [_neighbors(scene, i, geo.safe_radius) for i in range(n)]
    dest = []
    for o in items:
        offset = len(ep.placed.get(o.color, []))
        num = groups[o.color].bit_count()
        cols = (
            ep.cup_columns[o.color][offset : offset + num]
            if o.kind == "cup"
            else (0,) * num
        )
        if len(cols) != num:
            raise ValueError("incomplete cup reservations")
        dest.append(np.array([slot_id[f"slot/{o.color}/{col}"] for col in cols]))

    # F[remaining, previous slot]. Equal-size subsets with the same neighbours
    # share one geometric cost. Each keeps its own destination and continuation.
    dp = np.full((full + 1, len(anchors)), np.inf)
    dp[0] = 0
    first = np.full(n, np.inf)
    for layer in _layers(n):
        for i, o in enumerate(items):
            bit = 1 << i
            active = layer[(layer & bit) != 0]
            _, representatives, inverse = np.unique(
                active & near[i], return_index=True, return_inverse=True
            )
            risk = np.fromiter(
                (geo.step_cost(i, int(m), scene) for m in active[representatives]),
                float,
            )
            slot = dest[i][count[(full ^ active) & groups[o.color]]]
            base = risk[inverse] + distance[i, slot] + dp[active ^ bit, slot]
            if active[0] == full:
                first[i] = initial[i] + base[0]
            else:
                dp[active] = np.minimum(dp[active], base[:, None] + distance[i])
    return [items[i] for i in np.argsort(first, kind="stable")]
