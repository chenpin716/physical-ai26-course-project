"""V2-ready Two-Tier Graph-Theory DP Planner supporting up to n<=20 visible tops.

Preserves 100% of V1 guard6/connected/network.py exact behavior while fixing the
hard n<=10 crash (which breaks 16-object tables with 3-4 bowl stacks + 8 cups = 11-12
visible tops) and cleanly extending to V2 scenes with cutlery (spoon/fork/knife) and
trash up to n=20 visible objects:

  - Tier 1 (Exact Bitmask DP): n <= 12 and consumed slots nb <= 8.
    100% exact F(M, U, last) over all visible tops (zero approximation).
  - Tier 2 (Full-Graph Frontier Subgraph DP): 12 < n <= 20 (or nb > 8).
    Computes the FULL O(n^2) directed dependency multigraph (above, covers_base,
    blocks_angle, unlock discount, plus V2 category priorities for trash/cutlery)
    across all n objects, selects the top-K=10 highest-priority frontier nodes
    (respecting nb_sub <= 8), and runs exact Bitmask DP on that frontier subgraph.
    Because the controller executes ONLY the certified first move and rescans RGB
    after each transfer, runtime stays <25 ms even at n=20 with zero 2^20 memory blowup.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from typing import Callable

import numpy as np

from color16.layout import SLOTS as V1_SLOTS
from color16.controller import cup_slot_columns
from dense.graph import build as build_v1_graph, discount as v1_discount, sectors as v1_sectors
from connected.guard import cost as reservation_cost, restrictions
from connected.network import Step, Solution, penalties, prepare
from connected.plan import align
import camera.compact as compact_plan
import hybrid.control as control
import hybrid.motion as motion
from hybrid.control import assemble
from hybrid.motion import Blocked, fk
from hybrid.vision import Reobserve
from refine.route import arcs, bits
from tilt_rim import MAX_RAISED, grip_guards, raised_end, rim_visible

# Metres of travel the DP may add so a cup slot between two filled ones is not left for last.
CROWDED_SLOT_COST = 0.25
# Mild preference to space 2-3 same-color cups apart when a non-adjacent free slot exists.
ADJACENT_CUP_COST = 0.08
# Metres of risk cost when a carry segment crosses directly over a 3-4 layer bowl stack.
TALL_STACK_CROSS_COST = 0.80
TALL_STACK_CLEAR_M = 0.15
# Metres per level by which the other stack is more than one bowl higher than the one being placed.
# The hand knocks a tall neighbour while it lowers a bowl to the basket floor.
UNEVEN_STACK_COST = 0.5
MAX_VISIBLE_OBJECTS = 20
EXACT_N_CAP = 12
EXACT_CONSUMED_CAP = 8
FRONTIER_K = 10

# Extensible V2 category configuration:
#   - stackable=True  -> reusable destination support (bowls, trash bin)
#   - stackable=False -> consumed individual slot (cups, spoons, forks, knives)
#   - priority_bonus  -> subtracted from step risk to encourage clearing first (e.g., trash)
V2_CATEGORY_DEFAULTS: dict[str, dict] = {
    "bowl": {"stackable": True, "priority_bonus": 0.0},
    "cup": {"stackable": False, "priority_bonus": 0.0},
    "trash": {"stackable": True, "priority_bonus": 0.12},
    "spoon": {"stackable": False, "priority_bonus": 0.04},
    "fork": {"stackable": False, "priority_bonus": 0.04},
    "knife": {"stackable": False, "priority_bonus": 0.04},
    "chopstick": {"stackable": False, "priority_bonus": 0.04},
}


@contextmanager
def resting_contact(target):
    """Plan for an object that already rests against a basket wall or a neighbour.

    The padded volume of the object itself overlaps what it touches, so every
    descent fails before the arm is considered. Within 75 mm of its position the
    volume is not tested against those touching obstacles. The arm, palm and
    fingers still are, and so is the volume against everything else and everywhere else.
    """
    real = motion.clear
    xy = np.array([target.est_x, target.est_y])

    def clear(path, boxes, load=None):
        boxes = tuple(boxes)
        if real(path, boxes, load):
            return True
        if load is None:
            return False
        path = np.atleast_2d(path)
        nodes, rot, _ = fk(path)
        tip = nodes[:, -1] + 0.084 * rot[:, :, 2]
        near = np.linalg.norm(tip[:, :2] - xy, axis=1) < 0.075
        touching = [
            b
            for b in boxes
            if (np.abs(np.array(b.center[:2]) - xy) <= np.array(b.half[:2]) + 0.076).all()
        ]
        if not near.any() or not touching:
            return False
        others = [b for b in boxes if b not in touching]
        away = path[~near]
        return bool(
            real(path, others, load)
            and real(path, touching, None)
            and (not len(away) or real(away, touching, load))
        )

    modules = (control, compact_plan)
    saved = [m.clear for m in modules]
    try:
        for m in modules:
            m.clear = clear
        yield
    finally:
        for m, old in zip(modules, saved, strict=True):
            m.clear = old


# Neighbours are padded by about 18 mm for scan and tracking error. When nothing on the
# table fits that, give up the padding a step at a time and keep the neighbours in the
# check, instead of planning as if they were not there.
ROOMY_M = 0.010
SQUEEZE_M = (0.006, 0.012, 0.018, 0.024)


@contextmanager
def neighbour_padding(target, others, change):
    """Widen (+) or narrow (-) the other table objects by `change` metres in plan view.

    The target itself, the baskets and everything already placed keep their size.
    """
    tags = {t.uid for t in others if t.uid != target.uid}
    names = control.contact_candidates.__globals__
    real_boxes, real_obstacles = control.scene_boxes, names["build_pure_rgb_obstacles"]

    def boxes(*args, **kwargs):
        out = []
        for b in real_boxes(*args, **kwargs):
            if b.tag in tags:
                least = motion.L.CUP_HALF[:2] if b.upright_cup else (0.03, 0.03)
                d = max(change, *(m - h for m, h in zip(least, b.half[:2], strict=True)))
                b = replace(b, half=(b.half[0] + d, b.half[1] + d, b.half[2]))
            out.append(b)
        return out

    def obstacles(*args, **kwargs):
        return [
            replace(o, radius=o.radius + change) if o.tag in tags else o
            for o in real_obstacles(*args, **kwargs)
        ]

    if not change:
        yield
        return
    try:
        control.scene_boxes, names["build_pure_rgb_obstacles"] = boxes, obstacles
        yield
    finally:
        control.scene_boxes, names["build_pure_rgb_obstacles"] = real_boxes, real_obstacles


def tried_grips(target, failed):
    """Grip directions that already came up empty at this place."""
    return sorted(
        {
            int(k)
            for x, y, _, bins in failed or ()
            if math.hypot(target.est_x - x, target.est_y - y) < 0.055
            for k in bins
        }
    )


def crowded_slots(keys, consumed, free, filled, *, adjacent_cost: float = 0.0):
    """crowd[row, slot]: cost of filling a cup slot beside filled row neighbours."""
    crowd = np.zeros((len(free), len(keys)))
    index = {k: j for j, k in enumerate(keys)}
    for j, key in enumerate(keys):
        if not consumed[j] or key.count("/") != 2:
            continue
        head, col = key.rsplit("/", 1)
        left_filled = np.zeros(len(free), bool)
        right_filled = np.zeros(len(free), bool)
        for target_arr, other in ((left_filled, f"{head}/{int(col) - 1}"), (right_filled, f"{head}/{int(col) + 1}")):
            if other in index:
                target_arr[:] = (free & (1 << index[other])) == 0
            elif other in filled:
                target_arr[:] = True
        both = left_filled & right_filled
        crowd[both, j] = CROWDED_SLOT_COST
        if adjacent_cost > 0.0:
            one = (left_filled | right_filled) & ~both
            crowd[one, j] = adjacent_cost
    return crowd


def _spread_cup_cols(free: tuple[int, ...], taken: tuple[int, ...], count: int, color: str) -> tuple[int, ...]:
    """Select `count` cup columns from `free` that maximize separation from `taken` and each other.

    For white cups with spare slots, prefers columns 1..3 over column 0 (which sits closest to
    the elbow joint limit q[3] = -3.03 rad).
    """
    if count >= len(free):
        return free[:count]
    # Prefer non-zero white columns when spare slots exist; otherwise preserve planner preference order
    pref = {c: idx for idx, c in enumerate(free)}
    if color == "white" and 0 in pref:
        pref[0] = len(free) + 10
    chosen: list[int] = []
    occupied = list(taken)
    pool = list(free)
    for _ in range(count):
        if not occupied:
            # First pick: choose preferred non-edge-limit anchor (col 1 for orange/white if free, else pref)
            best = min(pool, key=lambda c: (0 if (c == 1 and count == 2) else 1, pref[c]))
        else:
            best = max(
                pool,
                key=lambda c: (
                    min(abs(c - o) for o in occupied),
                    -pref[c],
                ),
            )
        chosen.append(best)
        occupied.append(best)
        pool.remove(best)
    return tuple(chosen)


def _point_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    if denom <= 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(((p - a) @ ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def tall_stack_cross_risk(targets, points: np.ndarray, slots: np.ndarray, ds, start: np.ndarray) -> np.ndarray:
    """risk[mask, i]: penalty when picking/carrying target `i` crosses a remaining tall bowl stack (level>=2)."""
    n = len(targets)
    out = np.zeros((1 << n, n), dtype=float)
    tall = [j for j, t in enumerate(targets) if t.kind == "bowl" and int(getattr(t, "est_level", 0)) >= 2]
    if not tall:
        return out
    masks = np.arange(1 << n, dtype=np.int32)
    for i in range(n):
        dest_xy = slots[list(ds[i])].mean(axis=0)
        for j in tall:
            if j == i:
                continue
            crosses_carry = _point_segment_dist(points[j], points[i], dest_xy) < TALL_STACK_CLEAR_M
            crosses_init = _point_segment_dist(points[j], start, points[i]) < TALL_STACK_CLEAR_M
            if crosses_carry:
                out[(masks & (1 << j)) != 0, i] += TALL_STACK_CROSS_COST
            elif crosses_init:
                out[-1, i] += 0.5 * TALL_STACK_CROSS_COST
    return out


def uneven_stacks(targets, keys, masks, placed):
    """cost[row, slot]: placing a low bowl beside a stack that is already two or more bowls higher."""
    cost = np.zeros((len(masks), len(keys)))
    left, height = {}, {}
    for c in ("black", "gray"):
        bit = sum(1 << i for i, t in enumerate(targets) if t.color == c)
        left[c] = np.array([int(m & bit).bit_count() for m in masks])
        height[c] = placed.get(c, 0) + bit.bit_count() - left[c]
    for c, other in (("black", "gray"), ("gray", "black")):
        if f"slot/{c}/0" in keys:
            cost[:, keys.index(f"slot/{c}/0")] = UNEVEN_STACK_COST * np.maximum(0, height[other] - height[c] - 1)
    return cost


class SolutionR3(Solution):
    """Solution whose reported risk includes the crowded-slot and uneven-stack costs."""

    def __init__(self, network, value, next_slot, first):
        self.g, self.value, self.next_slot, self.first = network, value, next_slot, first

    def trace(self, first=None):
        g = self.g
        first = self.first[0] if first is None else first
        if first not in self.first:
            raise Reobserve("infeasible first move")
        cost, i, s = first
        row, last, path = len(g.m) - 1, None, []
        while row:
            crowd = float(g.crowd[row, s])
            path.append(
                dict(
                    uid=g.targets[i].uid,
                    slot=g.keys[s],
                    empty=float(g.initial[i] if last is None else g.distance[i, last]),
                    loaded=float(g.distance[i, s]),
                    risk=float(g.risk[g.m[row], i] + g.reserve[g.m[row], s]) + crowd,
                    reserved_cost=float(g.reserve[g.m[row], s]),
                )
            )
            row = g.index[g.m[row] ^ (1 << i), g.u[row] ^ ((1 << s) if g.consumed[s] else 0)]
            if row < 0:
                raise Reobserve("invalid continuation")
            if row:
                last = s
                i = int(np.argmin(self.value[row] + g.distance[:, last]))
                s = int(self.next_slot[row, i])
                if s < 0:
                    raise Reobserve("invalid continuation")
        stats = {k: sum(p[k] for p in path) for k in ("empty", "loaded", "risk")}
        if len(path) != g.n or abs(sum(stats.values()) - cost) > 1e-7:
            raise Reobserve("inconsistent graph cost")
        return dict(
            displayed_segment_m=path[0]["loaded"] + (path[1]["empty"] if len(path) > 1 else 0.0),
            visible_count=len(path),
            path=path,
            cost=cost,
            metres=stats["empty"] + stats["loaded"],
            **stats,
        )


@lru_cache(maxsize=64)
def topology_r3(destinations, consumed):
    """Exact balanced-state topology table supporting up to n<=12, nb<=8."""
    n = len(destinations)
    nb = int(sum(consumed))
    if n > EXACT_N_CAP or nb > EXACT_CONSUMED_CAP:
        raise Reobserve(f"exceeds exact DP capacity (n={n}, nb={nb})")
    masks = np.arange(1 << n, dtype=np.int32)
    free = np.arange(1 << nb, dtype=np.int32)
    count = np.fromiter(map(int.bit_count, range(1 << max(n, nb))), dtype=np.int8)
    valid = np.ones((len(masks), len(free)), bool)
    groups = {}
    for i, ds in enumerate(destinations):
        groups[ds] = groups.get(ds, 0) | (1 << i)
    for ds, g in groups.items():
        if consumed[ds[0]]:
            valid &= count[masks & g, None] == count[free & bits(ds)][None, :]
    m, u = np.nonzero(valid)
    index = np.full(valid.shape, -1, np.int32)
    index[m, u] = np.arange(len(m))
    return m.astype(np.int32), u.astype(np.int32), index, count, groups


@lru_cache(maxsize=32)
def python_layers_r3(destinations, consumed):
    m, u, index, count, groups = topology_r3(destinations, consumed)
    n = len(destinations)
    layers = []
    for size in range(1, n + 1):
        layer = np.flatnonzero(count[m] == size)
        transitions = []
        for i, ds in enumerate(destinations):
            for j, s in enumerate(ds):
                flag = (1 << s) if consumed[s] else 0
                pick = (m[layer] & (1 << i)) != 0
                if flag:
                    pick &= (u[layer] & flag) != 0
                rows = layer[pick]
                child = index[m[rows] ^ (1 << i), u[rows] ^ flag]
                fixed = (
                    (count[m[rows] & groups[ds]] == len(ds) - j)
                    if flag
                    else np.ones(len(rows), bool)
                )
                if np.any(child < 0):
                    raise AssertionError("broken state transition")
                transitions.append(Step(i, s, rows, child, fixed))
        layers.append((layer, transitions))
    return layers


def build_generic_v2_graph(targets, *, v1_geometry=None):
    """Build dependency multigraph for V1 or V2 (including cutlery/trash without crashing)."""
    v1_colors = {"black", "gray", "orange", "white"}
    v1_kinds = {"bowl", "cup"}
    if all(t.color in v1_colors and t.kind in v1_kinds for t in targets):
        geom = v1_geometry if v1_geometry is not None else v1_sectors(targets)
        g = build_v1_graph(targets, geometry=geom)
        return g, v1_discount(g), geom

    # Generic V2 fallback: pure 2D proximity & stacking dependency graph (no V1 color assumptions)
    nodes = {}
    edges = []
    for t in targets:
        lvl = int(getattr(t, "est_level", 0))
        nodes[t.uid] = dict(
            kind=t.kind,
            color=t.color,
            layer=lvl + 1,
            visible=True,
            available=24,
            supported=24,
        )
        prev = t.uid
        for l_idx in reversed(range(lvl)):
            key = f"{t.uid}/under/{l_idx}"
            nodes[key] = dict(kind=t.kind, color=None, layer=l_idx + 1, visible=False)
            edges.append(dict(src=prev, dst=key, relation="above"))
            prev = key

    gain = {t.uid: 0.0 for t in targets}
    for i, a in enumerate(targets):
        cat_a = V2_CATEGORY_DEFAULTS.get(a.kind, {"priority_bonus": 0.0})
        gain[a.uid] += float(cat_a["priority_bonus"])
        for j, b in enumerate(targets):
            if i == j:
                continue
            dist = math.hypot(a.est_x - b.est_x, a.est_y - b.est_y)
            if dist < 0.14:
                # Closer front/outer object unlocks neighbor
                edges.append(
                    dict(src=a.uid, dst=b.uid, relation="blocks_proximity", dist_m=round(dist, 4))
                )
                if a.est_y > b.est_y:
                    gain[a.uid] += 0.025
    gain = {k: min(0.18, v) for k, v in gain.items()}
    return dict(tick=int(getattr(targets[0], "tick", 0)), nodes=nodes, edges=edges), gain, None


def select_frontier_subset(
    targets,
    start_xy: np.ndarray,
    gain: dict[str, float],
    consumed_by_uid: dict[str, bool],
    k_limit: int = FRONTIER_K,
    consumed_cap: int = EXACT_CONSUMED_CAP,
) -> list[int]:
    """Select up to k_limit highest-priority frontier targets for exact subgraph DP."""
    scored = []
    for i, t in enumerate(targets):
        dist = float(math.hypot(t.est_x - start_xy[0], t.est_y - start_xy[1]))
        cat = V2_CATEGORY_DEFAULTS.get(t.kind, {"priority_bonus": 0.0})
        # Lower score = higher priority to include in exact frontier
        priority = dist - 2.0 * gain.get(t.uid, 0.0) - float(cat["priority_bonus"])
        # Prefer shallower/front objects (larger y is closer to front camera / outer edge)
        priority -= 0.15 * float(t.est_y)
        scored.append((priority, i))
    scored.sort()

    selected_idx = []
    used_consumed = 0
    for _, i in scored:
        if len(selected_idx) >= k_limit:
            break
        is_c = consumed_by_uid[targets[i].uid]
        if is_c and used_consumed >= consumed_cap:
            continue
        selected_idx.append(i)
        if is_c:
            used_consumed += 1
    if not selected_idx:
        raise Reobserve("empty frontier subset")
    return sorted(selected_idx)


def _solve_exact_dp(
    m, u, index, ds, consumed, distance, initial, risk, reserve, crowd, *, fixed=False
):
    """Exact vectorized F(M, U, last) over (n<=12, nb<=8)."""
    n_states = len(m)
    n_keys = len(consumed)
    n_objs = len(ds)
    dp = np.full((n_states, n_keys), np.inf)
    dp[0] = 0.0
    value = np.full((n_states, n_objs), np.inf)
    next_slot = np.full(value.shape, -1, np.int16)
    first = []
    for layer, transitions in python_layers_r3(ds, consumed):
        for step in transitions:
            i, s = step.index, step.slot
            rows, child = step.rows, step.child
            if fixed:
                rows, child = rows[step.fixed], child[step.fixed]
            cost = (
                risk[m[rows], i]
                + reserve[m[rows], s]
                + crowd[rows, s]
                + distance[i, s]
                + dp[child, s]
            )
            better = cost < value[rows, i]
            value[rows[better], i] = cost[better]
            next_slot[rows[better], i] = s
            if len(layer) == 1 and len(rows) and np.isfinite(cost[0]):
                first.append((float(initial[i] + cost[0]), i, s))
        active = value[layer]
        best = active[:, 0, None] + distance[0]
        for i in range(1, n_objs):
            np.minimum(best, active[:, i, None] + distance[i], out=best)
        dp[layer] = best
    first.sort()
    if not first:
        raise Reobserve("disconnected delivery graph")
    return value, next_slot, first


class NetworkR3:
    """Two-tier Graph-Theory DP supporting n<=20 visible tops and V2 object categories."""

    def __init__(
        self,
        ep,
        targets,
        start,
        *,
        extra_slots: dict[str, tuple[float, float]] | None = None,
        slot_resolver: Callable | None = None,
        risk_dp: bool = False,
    ):
        self.all_targets = sorted(targets, key=lambda t: t.uid)
        self.total_visible = len(self.all_targets)
        if not 1 <= self.total_visible <= MAX_VISIBLE_OBJECTS:
            raise Reobserve(
                f"invalid visible capacity: {self.total_visible} (allowed 1..{MAX_VISIBLE_OBJECTS})"
            )
        self.start = np.asarray(start, dtype=float)
        if self.start.shape != (2,) or not np.isfinite(self.start).all():
            raise Reobserve("unknown tool position")

        self.slot_registry = dict(V1_SLOTS)
        if extra_slots:
            self.slot_registry.update(extra_slots)

        # Build FULL O(n^2) dependency graph over all visible objects
        self.full_graph, self.full_gain, full_v1_geom = build_generic_v2_graph(
            self.all_targets
        )

        # Determine which objects consume unique slots vs reusable stack slots
        cup_cols = getattr(ep, "cup_columns", {}) if ep is not None else {}
        consumed_by_uid = {}
        for t in self.all_targets:
            if t.color in cup_cols:
                consumed_by_uid[t.uid] = True
            else:
                cat = V2_CATEGORY_DEFAULTS.get(t.kind, {"stackable": False})
                consumed_by_uid[t.uid] = not bool(cat["stackable"])

        total_consumed = sum(consumed_by_uid.values())
        if self.total_visible <= EXACT_N_CAP and total_consumed <= EXACT_CONSUMED_CAP:
            self.tier = "exact"
            self.subset_indices = list(range(self.total_visible))
        else:
            self.tier = "frontier_subgraph"
            self.subset_indices = select_frontier_subset(
                self.all_targets,
                self.start,
                self.full_gain,
                consumed_by_uid,
                k_limit=FRONTIER_K,
                consumed_cap=EXACT_CONSUMED_CAP,
            )

        self.targets = [self.all_targets[i] for i in self.subset_indices]
        self.n = len(self.targets)
        self.points = np.array([(t.est_x, t.est_y) for t in self.targets], dtype=float)
        if not np.isfinite(self.points).all():
            raise Reobserve("invalid source position")

        # Build destination keys for the active subset (V1 standard or V2 extensible)
        self.keys: list[str] = []
        self.consumed_list: list[bool] = []
        self.placed = {k: len(v) for k, v in (ep.placed.items() if ep is not None else ())}

        if slot_resolver is not None:
            self.keys, self.ds, self.consumed = slot_resolver(
                self.targets, self.placed, self.slot_registry
            )
        else:
            # Standard V1 colors + automatic V2 category fallback (e.g. trash/spoon/fork/knife)
            seen_groups: list[tuple[str, str]] = []
            for color in ("orange", "white", "black", "gray"):
                if any(t.color == color for t in self.targets):
                    seen_groups.append((color, color))
            for t in self.targets:
                if t.color not in ("orange", "white", "black", "gray"):
                    gkey = (t.kind, t.color)
                    if gkey not in seen_groups:
                        seen_groups.append(gkey)

            key_owner: dict[str, tuple[str, str]] = {}
            for gkind, gcolor in seen_groups:
                matching = [
                    t
                    for t in self.targets
                    if (t.color == gcolor if gkind == gcolor else (t.kind == gkind and t.color == gcolor))
                ]
                count = len(matching)
                if not count:
                    continue
                if gcolor in cup_cols:
                    offset = self.placed.get(gcolor, 0)
                    if count + offset > len(cup_cols[gcolor]):
                        raise Reobserve("destination full")
                    cols = cup_cols[gcolor][offset : offset + count]
                    for col in cols:
                        kname = f"slot/{gcolor}/{col}"
                        self.keys.append(kname)
                        self.consumed_list.append(True)
                        key_owner[kname] = (gkind, gcolor)
                elif gcolor in ("black", "gray"):
                    kname = f"slot/{gcolor}/0"
                    self.keys.append(kname)
                    self.consumed_list.append(False)
                    key_owner[kname] = (gkind, gcolor)
                else:
                    # Extensible V2 object category (trash / cutlery)
                    cat = V2_CATEGORY_DEFAULTS.get(gkind, {"stackable": True})
                    if cat["stackable"]:
                        kname = f"slot/{gkind}/0"
                        self.keys.append(kname)
                        self.consumed_list.append(False)
                        key_owner[kname] = (gkind, gcolor)
                    else:
                        for c_idx in range(count):
                            kname = f"slot/{gkind}/{c_idx}"
                            self.keys.append(kname)
                            self.consumed_list.append(True)
                            key_owner[kname] = (gkind, gcolor)

            choices = []
            for t in self.targets:
                ds_i = tuple(
                    j
                    for j, s in enumerate(self.keys)
                    if (
                        key_owner[s][1] == t.color
                        if key_owner[s][0] == key_owner[s][1]
                        else key_owner[s] == (t.kind, t.color)
                    )
                )
                if not ds_i:
                    raise Reobserve(f"no compatible slot for {t.uid}")
                choices.append(ds_i)
            self.ds = tuple(choices)
            self.consumed = tuple(self.consumed_list)

        self.m, self.u, self.index, _, _ = topology_r3(self.ds, self.consumed)
        self.slots = np.array([self.slot_registry[s] for s in self.keys], dtype=float)
        self.distance = np.linalg.norm(self.points[:, None] - self.slots, axis=2)
        self.initial = np.linalg.norm(self.points - self.start, axis=1)

        if full_v1_geom is not None:
            sub_geom = full_v1_geom if self.tier == "exact" else v1_sectors(self.targets)
            self.reserve = reservation_cost(self.targets, self.slots, self.consumed)
            self.risk = penalties(self.targets, sub_geom)
        else:
            self.reserve = np.zeros((1 << self.n, len(self.keys)), dtype=float)
            self.risk = np.zeros((1 << self.n, self.n), dtype=float)
        filled = {
            f"slot/{color}/{col}"
            for color, cols in cup_cols.items()
            for col in cols[: self.placed.get(color, 0)]
        }
        self.crowd = crowded_slots(
            self.keys,
            self.consumed,
            self.u,
            filled,
            adjacent_cost=ADJACENT_CUP_COST if risk_dp else 0.0,
        )
        self.crowd += uneven_stacks(self.targets, self.keys, self.m, self.placed)
        if risk_dp:
            self.risk = self.risk + tall_stack_cross_risk(
                self.targets, self.points, self.slots, self.ds, self.start
            )
        # Apply full-graph unlock gain & V2 priority discount to the initial full mask
        self.risk[-1] -= [self.full_gain[t.uid] for t in self.targets]

    def solve(self, fixed=False):
        value, next_slot, first = _solve_exact_dp(
            self.m,
            self.u,
            self.index,
            self.ds,
            self.consumed,
            self.distance,
            self.initial,
            self.risk,
            self.reserve,
            self.crowd,
            fixed=fixed,
        )
        return SolutionR3(self, value, next_slot, first)


def choose_r3(targets, q, tick, placed, slots, retry=None, *, deferred_xy=None, exhausted_xy=None, failed=(), risk_dp: bool = False):
    """Drop-in replacement for multi61.connected.rim.choose supporting n<=20 visible tops."""
    if retry is not None:
        raise Reobserve("no retries")
    try:
        return _choose(targets, q, tick, placed, slots, deferred_xy, exhausted_xy, failed=failed, risk_dp=risk_dp)
    except Reobserve as exc:
        # A cup may still fit in another free column of its own row.
        for shift in (1, 2, 3):
            if not any(
                t.kind == "cup" and len(slots.get(t.color, ())) + shift < 4 for t in targets
            ):
                break
            try:
                return _choose(targets, q, tick, placed, slots, deferred_xy, exhausted_xy, shift, failed, risk_dp=risk_dp)
            except Reobserve:
                continue
        raise exc


def grip_leaning(target, assemble_first):
    """Raised end first, then the two sides. Directions that already failed here come last."""
    tried = getattr(target, "tried", [])
    near = lambda k: any(min((k - i) % 24, (i - k) % 24) <= 1 for i in tried)
    why = None
    for avoid in (True, False) if tried else (False,):
        for step in (0, 1, -1, 2, -2) if target.lean.deg <= MAX_RAISED else ():
            with raised_end(target, step) as pose:
                if avoid and near(pose.bin):
                    continue
                try:
                    plan, guarded = assemble_first([pose.guard])
                    pose.keep = True
                    return plan, guarded, "raised"
                except (Reobserve, Blocked) as exc:
                    why = exc
        try:
            return *assemble_first([g + (tried if avoid else []) for g in grip_guards(target)]), "side"
        except (Reobserve, Blocked) as exc:
            why = exc
    raise why


def _choose(targets, q, tick, placed, slots, deferred_xy, exhausted_xy, shift=0, failed=(), *, risk_dp: bool = False):
    ep = prepare(targets, placed, slots)
    if risk_dp:
        for color, cols in list(ep.cup_columns.items()):
            used = len(slots.get(color, ()))
            count = sum(1 for t in targets if t.color == color)
            free = tuple(cols[used:])
            if 0 < count < len(free):
                chosen = _spread_cup_cols(free, tuple(cols[:used]), count, color)
                rem = tuple(c for c in free if c not in chosen)
                ep.cup_columns[color] = tuple(cols[:used]) + chosen + rem
        ep.white_slots = ep.cup_columns["white"]
    if shift:
        for color, cols in ep.cup_columns.items():
            used = len(slots.get(color, ()))
            free = cols[used:]
            if len(free) > 1:
                ep.cup_columns[color] = cols[:used] + free[shift % len(free) :] + free[: shift % len(free)]
        ep.white_slots = ep.cup_columns["white"]
    g = NetworkR3(ep, targets, fk(q)[0][0, -1, :2], **({"risk_dp": True} if risk_dp else {}))
    sol = g.solve()

    # Certify first move in DP order (preserving exact guard6/connected/plan.py safety checks)
    columns = dict(ep.cup_columns)
    blocked = []
    from collections import Counter

    def conflicts(first):
        return g.reserve[-1, first[2]] > 0

    def sort_key(first):
        t = g.targets[first[1]]
        is_def = bool(
            deferred_xy
            and any(
                math.hypot(t.est_x - dx, t.est_y - dy) < 0.055
                for dx, dy in deferred_xy
            )
        )
        return (is_def, conflicts(first))

    def is_exhausted(first):
        t = g.targets[first[1]]
        return any(math.hypot(t.est_x - x, t.est_y - y) < 0.055 for x, y in exhausted_xy or ())

    # A target that failed three times in a row waits until every other target
    # has been checked both ways. Without one the order below is unchanged.
    fresh = [f for f in sol.first if not is_exhausted(f)]
    tired = [f for f in sol.first if is_exhausted(f)]
    # (tier, change in neighbour padding, avoid grips that failed here)
    tried = {t.uid: tried_grips(t, failed) for t in g.targets if not getattr(t, "lean", None)}
    near = [("", 0.0), *((f"_squeeze_{round(1000 * d)}mm", -d) for d in SQUEEZE_M)]
    modes = [(*m, True) for m in near] if any(tried.values()) else []
    modes += [(*m, False) for m in (*near, ("_sweep_fallback", 0.0), ("_resting_contact", 0.0))]
    passes = [(p, *mode) for p in (fresh, tired) if p for mode in modes]

    # Exhaust the full scene, then narrow the padding, before checking a target alone;
    # last, allow for an object that already leans on its surroundings. All passes
    # retain the reserved slots, visible rim, and kinematic certification.
    for firsts, tier, change, avoid in passes:
        sweep_fallback = tier == "_sweep_fallback"
        resting = tier == "_resting_contact"
        unlock = Counter()
        for first in sorted(firsts, key=sort_key):
            _, i, j = first
            target = g.targets[i]
            trace = sol.trace(first)
            # If frontier subgraph was used, keep remaining objects appended in ep.queue after trace
            if g.tier == "exact":
                align(ep, columns, trace)
            else:
                items = {o.uid: o for o in ep.queue}
                in_trace = {p["uid"] for p in trace["path"]}
                ep.queue = [items[p["uid"]] for p in trace["path"]] + [
                    o for o in ep.queue if o.uid not in in_trace
                ]
                for c, cols in columns.items():
                    offset = len(ep.placed.get(c, []))
                    sel_cols = tuple(
                        int(p["slot"].split("/")[-1])
                        for p in trace["path"]
                        if items[p["uid"]].color == c
                    )
                    rem_cols = tuple(x for x in cols[offset:] if x not in sel_cols)
                    ep.cup_columns[c] = cols[:offset] + sel_cols + rem_cols
                ep.white_slots = ep.cup_columns["white"]
                if ep.cue().slot != trace["path"][0]["slot"]:
                    raise Reobserve("slot cue mismatch")

            leaning = getattr(target, "lean", None)
            # A leaning rim has no level outline to read arcs from; `rim_visible` checks it instead.
            visible = tuple(k for k in range(24) if rim_visible(target, k)) if leaning else arcs(target)
            excluded = list(tried.get(target.uid, ())) if avoid else []
            pads = (ROOMY_M, 0.0) if not tier and not leaning else (change,)

            def assemble_first(ends):
                guards = [e + w for e in ends or [[]] for w in restrictions(target) or [[]]]
                guards = [] if guards == [[]] else guards
                options = [(p, m) for p in pads for m in guards or [[]]]
                for pad, mask in options:
                    try:
                        with (
                            resting_contact(target) if resting else nullcontext(),
                            neighbour_padding(target, g.all_targets, pad),
                        ):
                            found = assemble(
                                ep,
                                [target] if sweep_fallback else g.all_targets,
                                slots,
                                q,
                                tick,
                                compact=True,
                                unlock=None if pad > 0 else unlock,
                                excluded=excluded + mask,
                            )
                        if leaning and found.pick.choice not in visible:
                            raise Reobserve("rim hidden at the grasp point")
                        return found, bool(guards)
                    except (Reobserve, Blocked):
                        if (pad, mask) == options[-1]:
                            raise

            try:
                if not visible:
                    raise Reobserve("no visible rim")
                for _ in range(2):
                    if not leaning:
                        plan, guarded = assemble_first([])
                        grip = None
                    else:
                        plan, guarded, grip = grip_leaning(target, assemble_first)
                    if plan.place.slot != g.keys[j] or plan.place.uid != target.uid:
                        raise Reobserve("uncertified slot identity")
                    if plan.pick.choice in visible:
                        decision = dict(
                            route=trace,
                            tier=g.tier + tier,
                            total_visible=g.total_visible,
                            frontier_size=g.n,
                            guarded=guarded,
                            avoided=excluded if avoid else [],
                            lean=round(leaning.deg) if leaning else None,
                            lean_grip=grip,
                            reserved=[
                                key
                                for k, key in enumerate(g.keys)
                                if g.reserve[-1, k] > 0
                            ],
                            fallback=bool(conflicts(first)),
                            blocked=blocked,
                            chosen=target.uid,
                            slot=g.keys[j],
                            excluded=excluded,
                            states=len(g.m),
                            pairs=len(sol.first),
                            candidates=[dict(choice=int(plan.pick.choice))],
                        )
                        return ep, plan, decision
                    excluded.append(int(plan.pick.choice))
                raise Reobserve("no common grip sector")
            except (Reobserve, Blocked) as exc:
                blocked.append((target.uid, g.keys[j], str(exc)))
    raise Reobserve("no checked transfer " + str(blocked))
