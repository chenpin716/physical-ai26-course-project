"""Slot-aware search over visible tops. Rebuild after each RGB rescan."""

from collections import Counter
import numpy as np
from camera.online import shortest, NoRoute
from color16.controller import cup_slot_columns
from color16.layout import SLOTS
from hybrid.control import assemble
from hybrid.motion import fk, clear
from hybrid.ordering import _layers, _neighbors
from hybrid.vision import Reobserve, NORMAL, TANGENT, dispatch
from pilot.tracking import geometry
from scripts.sadp.dp_planner import BitmaskDPPlanner, SceneObject


def bits(x):
    return sum(1 << int(i) for i in x)


def arcs(target):
    try:
        return geometry(target.mask, target.kind == "cup")[2] if target.pickable else ()
    except Reobserve:
        return ()


def blockers(item, other):
    """Broad finger envelope for ranking only. assemble() must still certify every joint path."""
    radius = 0.033 if item.kind == "cup" else 0.057
    v = np.array([other.est_x - item.est_x, other.est_y - item.est_y])
    # Ignore a shorter neighbour only if it cannot reach the finger band.
    if other.est_height + 0.045 < item.est_height:
        return 0
    gap = np.hypot(
        np.maximum(abs(NORMAL @ v - radius) - 0.028, 0),
        np.maximum(abs(TANGENT @ v) - 0.012, 0),
    )
    return bits(np.flatnonzero(gap < (0.078 if other.kind == "bowl" else 0.071)))


def rank(ep, targets, start, penalty=0.09):
    items = sorted(ep.queue, key=lambda x: x.uid)
    by = {t.uid: t for t in targets}
    n = len(items)
    if (
        not 1 <= n <= 16
        or len(by) != n
        or len(targets) != n
        or not np.isfinite(start).all()
    ):
        raise Reobserve("invalid DP input")
    targets = [by[x.uid] for x in items]
    visible = [bits(arcs(t)) for t in targets]
    scene = [SceneObject(t.uid, t.est_x, t.est_y, t.est_height) for t in targets]
    geo = BitmaskDPPlanner(height_priority_bonus=0.0)
    full = (1 << n) - 1
    groups = {
        c: bits(i for i, o in enumerate(items) if o.color == c)
        for c in ep.cup_columns.keys() | {o.color for o in items}
    }
    destinations = []
    for item in items:
        offset = len(ep.placed.get(item.color, []))
        count = groups[item.color].bit_count()
        cols = (
            ep.cup_columns[item.color][offset : offset + count]
            if item.kind == "cup"
            else (0,) * count
        )
        if len(cols) != count:
            raise Reobserve("incomplete slots")
        destinations.append([f"slot/{item.color}/{col}" for col in cols])
    keys = sorted({s for row in destinations for s in row})
    dest = [np.array([keys.index(s) for s in row]) for row in destinations]
    anchor = np.array([SLOTS[s] for s in keys])
    points = np.array([(o.x, o.y) for o in items])
    distance = np.linalg.norm(points[:, None] - anchor, axis=2)
    initial = np.linalg.norm(points - start, axis=1)
    count = np.fromiter(map(int.bit_count, range(full + 1)), dtype=np.int8)
    dp = np.full((full + 1, len(keys)), np.inf)
    dp[0] = 0
    first = np.full(n, np.inf)
    neighbors = []
    for i, t in enumerate(targets):
        masks = {
            j: m for j, u in enumerate(targets) if j != i and (m := blockers(t, u))
        }
        near = _neighbors(scene, i, geo.safe_radius) | bits(masks)
        neighbors.append((near, masks))
    # F[remaining, last slot], including the next destination index for each colour.
    for size, layer in enumerate(_layers(n), 1):
        for i, item in enumerate(items):
            bit = 1 << i
            active = layer[(layer & bit) != 0]
            near, masks = neighbors[i]
            unique, rep, inverse = np.unique(
                active & near, return_index=True, return_inverse=True
            )
            risk = []
            for key, idx in zip(unique, rep, strict=True):
                # Reach cost depends on the number remaining, including distant objects.
                free = visible[i]
                for j, mask in masks.items():
                    if int(key) & (1 << j):
                        free &= ~mask
                lost = 1 - free.bit_count() / max(1, visible[i].bit_count())
                risk.append(
                    geo.step_cost(i, int(active[idx]), scene)
                    + penalty * (lost + 2 * (free == 0))
                )
            slot = dest[i][count[(full ^ active) & groups[item.color]]]
            cost = np.array(risk)[inverse] + distance[i, slot] + dp[active ^ bit, slot]
            if size == n:
                first[i] = initial[i] + cost[0]
            else:
                dp[active] = np.minimum(dp[active], cost[:, None] + distance[i])
    return [items[i] for i in np.argsort(first, kind="stable")], dict(
        zip([o.uid for o in items], first.tolist(), strict=True)
    )


def choose(targets, q, tick, placed, slots, retry=None):
    ep = dispatch(targets, placed, defer_order=True)
    for color, cols in ep.cup_columns.items():
        used = slots.get(color, [])
        taken = tuple(i for i in range(4) if f"slot/{color}/{i}" in used)
        if len(taken) != len(used) or len(used) != len(placed.get(color, [])):
            raise Reobserve("slot history")
        order = tuple(dict.fromkeys((*cols, *cup_slot_columns(color, 4))))
        ep.cup_columns[color] = taken + tuple(i for i in order if i not in taken)
    ep.white_slots = ep.cup_columns["white"]
    queue, cost = rank(ep, targets, fk(q)[0][0, -1, :2])
    pending = [o for o in queue if not retry or o.uid == retry[0]]
    blocked = []
    unlock = Counter()
    while pending:
        pending.sort(key=lambda o: (-unlock[o.uid], cost[o.uid]))
        item = pending.pop(0)
        ep.queue = [item] + [o for o in queue if o != item]
        visible = arcs(next(t for t in targets if t.uid == item.uid))
        if not visible:
            blocked.append((item.uid, "no visible rim"))
            continue
        excluded = [retry[1]] if retry else []
        try:
            for _ in range(2):
                plan = assemble(
                    ep,
                    targets,
                    slots,
                    q,
                    tick,
                    compact=True,
                    unlock=unlock,
                    excluded=excluded,
                )
                if plan.pick.choice in visible:
                    return (
                        ep,
                        plan,
                        dict(
                            cost=cost,
                            blocked=blocked,
                            chosen=item.uid,
                            excluded=excluded,
                        ),
                    )
                excluded.append(int(plan.pick.choice))
            raise Reobserve("no common grip sector")
        except Reobserve as exc:
            blocked.append((item.uid, str(exc)))
    raise Reobserve("no checked transfer " + str(blocked))


def transit(q, leg, boxes, plan, samples):
    # Only replace a free-space leg. Near waypoints belong to the policy.
    if leg.name not in ("approach", "carry", "home"):
        return samples, "nominal"

    def valid():
        path = np.vstack([q, samples])
        if leg.name == "carry":
            from camera.compact import carry_reserve

            if not clear(
                path[min(len(path) // 3, 12) :], carry_reserve(boxes), leg.load
            ):
                return False
        return clear(path, boxes, leg.load)

    try:
        kind, candidate, _ = shortest(q, samples, leg, boxes, plan.yaw, plan.offset)
    except NoRoute:
        if not valid():
            raise
        return samples, "nominal"
    if len(candidate) <= len(samples) or not valid():
        return candidate, kind
    return samples, "nominal"
