"""Directed move graph and exact subset DP over exposed objects and compatible slots.

A state (M,U,last) stores the objects and cup destinations still free and the
last release node. Bowl supports stay in the graph after use. Costs estimate
centre travel in the horizontal plane, before joint-space certification.
"""

import math
from .guard import cost as reservation_cost
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from color16.layout import SLOTS
from color16.controller import cup_slot_columns
from hybrid.vision import Reobserve, dispatch
from hybrid.ordering import _neighbors
from refine.route import bits
from dense.graph import build, discount, sectors
from scripts.sadp.dp_planner import BitmaskDPPlanner, SceneObject


def prepare(targets, placed, slots):
    ep = dispatch(targets, placed, defer_order=True)
    for color in ("white", "orange", "black", "gray"):
        used = slots.get(color, [])
        if len(used) != len(placed.get(color, [])) or any(
            s not in SLOTS or s.split("/")[1] != color for s in used
        ):
            raise Reobserve("invalid placement history")
        if color not in ep.cup_columns:
            continue
        taken = tuple(int(s.split("/")[-1]) for s in used)
        if len(taken) != len(set(taken)):
            raise Reobserve("cup slot already used")
        order = tuple(
            dict.fromkeys((*ep.cup_columns[color], *cup_slot_columns(color, 4)))
        )
        ep.cup_columns[color] = taken + tuple(i for i in order if i not in taken)
    ep.white_slots = ep.cup_columns["white"]
    return ep


@dataclass(frozen=True)
class Step:
    index: int
    slot: int
    rows: np.ndarray
    child: np.ndarray
    fixed: np.ndarray


@lru_cache(maxsize=10)
def topology(destinations, consumed):
    # Group states by remaining cardinality. Only materialize balanced states:
    # the number of unused slots equals the remaining cups of each colour.
    n = len(destinations)
    nb = int(sum(consumed))
    if n > 10 or nb > 8:
        raise Reobserve("invalid visible V1 capacity")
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


@lru_cache(maxsize=4)
def python_layers(destinations, consumed):
    # Materialize vectorized transitions only if running the Python reference.
    m, u, index, count, groups = topology(destinations, consumed)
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


def penalties(targets, geometry):
    geo = BitmaskDPPlanner(height_priority_bonus=0.0)
    scene = [SceneObject(t.uid, t.est_x, t.est_y, t.est_height) for t in targets]
    masks = np.arange(1 << len(targets))
    counts = np.fromiter(map(int.bit_count, range(len(masks))), int)
    result = np.zeros((len(masks), len(targets)))
    for i, t in enumerate(targets):
        visible, limits = geometry[i]
        near = _neighbors(scene, i, geo.safe_radius) | bits(limits)
        active = masks[masks & (1 << i) > 0]
        # Only costs weighted by remaining cardinality distinguish distant subsets.
        obj = scene[i]
        key = active & near
        if (
            math.hypot(obj.x - geo.robot_xy[0], obj.y - geo.robot_xy[1])
            > geo.reach_soft_limit
            or obj.has_trash
            or obj.name == "bowl_1"
            or obj.fail_count
            or geo.height_priority_bonus
        ):
            key = (key << 5) | counts[active]
        _, rep, inverse = np.unique(
            key,
            return_index=True,
            return_inverse=True,
        )
        values = []
        for mask in active[rep].tolist():
            free = visible
            for j, blocked in limits.items():
                if mask & (1 << j):
                    free &= ~blocked
            lost = 1 - free.bit_count() / max(1, visible.bit_count())
            values.append(
                geo.step_cost(i, mask, scene) + 0.09 * (lost + 2 * (not free))
            )
        result[active, i] = np.asarray(values)[inverse]
    return result


class Network:
    def __init__(self, ep, targets, start):
        self.targets = sorted(targets, key=lambda t: t.uid)
        geometry = sectors(self.targets)
        self.graph = build(self.targets, geometry=geometry)
        self.gain = discount(self.graph)
        self.start = np.asarray(start, dtype=float)
        if self.start.shape != (2,) or not np.isfinite(self.start).all():
            raise Reobserve("unknown tool position")
        self.n = len(targets)
        self.points = np.array([(t.est_x, t.est_y) for t in self.targets])
        if not np.isfinite(self.points).all():
            raise Reobserve("invalid source position")
        choices = []
        self.keys = []
        self.placed = {k: len(v) for k, v in ep.placed.items()}
        for color in ("orange", "white", "black", "gray"):
            count = sum(t.color == color for t in targets)
            if not count:
                continue
            offset = self.placed.get(color, 0)
            if count + offset > 4:
                raise Reobserve("destination full")
            cols = (
                ep.cup_columns[color][offset : offset + count]
                if color in ep.cup_columns
                else (0,)
            )
            self.keys.extend(f"slot/{color}/{col}" for col in cols)
        for t in self.targets:
            choices.append(
                tuple(j for j, s in enumerate(self.keys) if s.split("/")[1] == t.color)
            )
        self.ds = tuple(choices)
        self.consumed = tuple(s.split("/")[1] in ep.cup_columns for s in self.keys)
        self.m, self.u, self.index, _, _ = topology(self.ds, self.consumed)
        self.slots = np.array([SLOTS[s] for s in self.keys])
        self.distance = np.linalg.norm(self.points[:, None] - self.slots, axis=2)
        self.initial = np.linalg.norm(self.points - self.start, axis=1)
        self.reserve = reservation_cost(self.targets, self.slots, self.consumed)
        self.risk = penalties(self.targets, geometry)
        self.risk[-1] -= [self.gain[t.uid] for t in self.targets]

    def describe(self):
        nodes = {"tool": self.start.tolist()}
        nodes.update(
            {
                key: point.tolist()
                for key, point in zip(self.keys, self.slots, strict=True)
            }
        )
        edges = []
        for i, t in enumerate(self.targets):
            nodes[t.uid] = self.points[i].tolist()
            edges.append(("tool", t.uid, "empty", self.initial[i]))
            edges.extend(
                (t.uid, self.keys[j], "loaded", self.distance[i, j]) for j in self.ds[i]
            )
            edges.extend(
                (s, t.uid, "empty", self.distance[i, j])
                for j, s in enumerate(self.keys)
            )
        return dict(
            nodes=nodes,
            edges=edges,
            states=len(self.m),
            reusable=[
                s for s, f in zip(self.keys, self.consumed, strict=True) if not f
            ],
        )

    def solve(self, fixed=False):
        if fixed:
            return Solution(self, True)
        try:
            from ._reserve import solve
        except ImportError:
            return Solution(self, False)
        result = Solution.__new__(Solution)
        result.g = self
        cups = bits(i for i, c in enumerate(self.consumed) if c)
        if cups != (1 << sum(self.consumed)) - 1:
            raise Reobserve("invalid slot order")
        result.value, result.next_slot, result.first = solve(
            self.m,
            self.u,
            self.index,
            np.array([bits(x) for x in self.ds]),
            cups,
            self.distance,
            self.initial,
            self.risk,
            self.reserve,
        )
        result.first.sort()
        if not result.first:
            raise Reobserve("disconnected delivery graph")
        return result


class Solution:
    def __init__(self, network, fixed):
        g = self.g = network
        # F(M,U,last) = min_i E(last,i) + risk(i,M) +
        #                         min_s [L(i,s) + F(M-i,U-s,s)].
        dp = np.full((len(g.m), len(g.keys)), np.inf)
        dp[0] = 0
        self.value = np.full((len(g.m), g.n), np.inf)
        self.next_slot = np.full(self.value.shape, -1, np.int16)
        self.first = []
        for layer, transitions in python_layers(g.ds, g.consumed):
            for step in transitions:
                i, s = step.index, step.slot
                rows, child = step.rows, step.child
                if fixed:
                    rows, child = rows[step.fixed], child[step.fixed]
                cost = (
                    g.risk[g.m[rows], i]
                    + g.reserve[g.m[rows], s]
                    + g.distance[i, s]
                    + dp[child, s]
                )
                better = cost < self.value[rows, i]
                self.value[rows[better], i] = cost[better]
                self.next_slot[rows[better], i] = s
                if len(layer) == 1 and len(rows) and np.isfinite(cost[0]):
                    self.first.append((float(g.initial[i] + cost[0]), i, s))
            # One contiguous min-plus reduction per layer. Only write it back once.
            active = self.value[layer]
            best = active[:, 0, None] + g.distance[0]
            for i in range(1, g.n):
                np.minimum(best, active[:, i, None] + g.distance[i], out=best)
            dp[layer] = best
        self.first.sort()
        if not self.first:
            raise Reobserve("disconnected delivery graph")

    def trace(self, first=None):
        g = self.g
        cost, i, s = self.first[0] if first is None else first
        if (cost, i, s) not in self.first:
            raise Reobserve("infeasible first move")
        row = len(g.m) - 1
        last = None
        path = []
        while row:
            t = g.targets[i]
            empty = g.initial[i] if last is None else g.distance[i, last]
            loaded = g.distance[i, s]
            path.append(
                dict(
                    uid=t.uid,
                    slot=g.keys[s],
                    empty=float(empty),
                    loaded=float(loaded),
                    risk=float(g.risk[g.m[row], i] + g.reserve[g.m[row], s]),
                    reserved_cost=float(g.reserve[g.m[row], s]),
                )
            )
            row = g.index[
                g.m[row] ^ (1 << i), g.u[row] ^ ((1 << s) if g.consumed[s] else 0)
            ]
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
        segment = path[0]["loaded"] + (path[1]["empty"] if len(path) > 1 else 0.0)
        return dict(
            displayed_segment_m=segment,
            visible_count=len(path),
            path=path,
            cost=cost,
            metres=stats["empty"] + stats["loaded"],
            **stats,
        )
