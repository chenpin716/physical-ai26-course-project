"""V2 DP planner for many same-category instances, table bowl stacks, and basket slots/stack levels.

The DP picks *which instance* next (the policy is told by category text + a target mask), so identical
instances never need a name in the instruction. Geometry costs reuse the V1 ``BitmaskDPPlanner.step_cost``.

Feasibility (hard constraints, not costs):
  - A bowl in a table stack can be picked only after every bowl above it is gone (top first).
  - Each category has a destination: bowls stack in the green basket (one stack, ``BOWL_STACK_CAP`` high);
    cups fill the red basket's 2 x 2 slots; cutlery fills the white basket's 4 rows. Trash (later) has no slots.
Re-plan from the observed scene after every Place (positions and basket contents change).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from scripts.sadp.dp_planner import BitmaskDPPlanner, SceneObject

CATEGORY_BASKET = {"bowls": "green_basket", "cups": "red_basket", "cutlery": "white_basket", "trash": "trash_bin"}
CATEGORY_WORD = {"bowls": "bowl", "cups": "cup", "cutlery": "utensil", "trash": "trash"}
HEIGHTS = {"bowls": 0.055, "cups": 0.095, "cutlery": 0.015, "trash": 0.030}
BOWL_STACK_CAP = 4
# Basket-local slot centres (m); must match layout.BASKET_SLOTS (tests/test_v2_layout.py).
SLOTS = {
    "green_basket": ((0.0, 0.0),),
    "red_basket": ((-0.060, -0.048), (0.060, -0.048), (-0.060, 0.048), (0.060, 0.048)),
    "white_basket": ((0.0, -0.014), (0.0, 0.014), (0.0, -0.004), (0.0, 0.004)),
    "trash_bin": ((0.0, 0.0),),
}


@dataclass(frozen=True)
class Instance:
    name: str
    category: str
    x: float
    y: float
    below: str | None = None  # table stack: the instance this one rests on
    fail_count: int = 0


@dataclass
class Baskets:
    """Observed basket contents: per basket, the occupied slot indices; green also counts its bowl stack."""

    used_slots: dict[str, set[int]] = field(default_factory=lambda: {b: set() for b in SLOTS})
    bowl_stack: int = 0


@dataclass(frozen=True)
class Step:
    instance: str
    category: str
    basket: str
    slot: int
    level: int  # 0 = basket floor; bowls stack upward

    def texts(self) -> tuple[str, str]:
        word = CATEGORY_WORD[self.category]
        container = self.basket.replace("_", " ")
        return f"Pick the {word}.", f"Place the {word} into the {container}."


def pickable(i: int, mask: int, objs: list[Instance], index: dict[str, int]) -> bool:
    """True if no remaining instance rests on objs[i]."""
    name = objs[i].name
    for j, o in enumerate(objs):
        if j != i and mask >> j & 1 and o.below == name:
            return False
    return True


class MultiInstanceDPPlanner:
    def __init__(self, geometry: BitmaskDPPlanner | None = None, max_exact: int = 13) -> None:
        self.geometry = geometry or BitmaskDPPlanner()
        self.max_exact = max_exact

    def _scene(self, objs: list[Instance]) -> list[SceneObject]:
        # Stacked bowls stand taller: their height is the stack top seen from the side.
        levels = {o.name: 0 for o in objs}
        by_name = {o.name: o for o in objs}
        for o in objs:
            k, cur = 0, o
            while cur.below is not None and cur.below in by_name:
                k, cur = k + 1, by_name[cur.below]
            levels[o.name] = k
        return [SceneObject(o.name, o.x, o.y, HEIGHTS[o.category] + 0.034 * levels[o.name], fail_count=o.fail_count)
                for o in objs]

    def _cost(self, i: int, mask: int, objs: list[Instance], scene: list[SceneObject]) -> float:
        # Members of the same table stack are not "neighbours" of each other.
        stack_mates = 0
        for j, o in enumerate(objs):
            if j != i and mask >> j & 1 and (o.below == objs[i].name or objs[i].below == o.name):
                stack_mates |= 1 << j
        return self.geometry.step_cost(i, mask & ~stack_mates, scene)

    def order(self, objs: list[Instance]) -> list[int]:
        n = len(objs)
        if n == 0:
            return []
        index = {o.name: k for k, o in enumerate(objs)}
        scene = self._scene(objs)
        if n > self.max_exact:
            return self._greedy(objs, scene, index)
        full = (1 << n) - 1
        dp = [math.inf] * (1 << n)
        choice = [-1] * (1 << n)
        dp[0] = 0.0
        for mask in range(1, full + 1):
            m = mask
            while m:
                lsb = m & -m
                i = lsb.bit_length() - 1
                m ^= lsb
                if dp[mask ^ lsb] == math.inf or not pickable(i, mask, objs, index):
                    continue
                v = self._cost(i, mask, objs, scene) + dp[mask ^ lsb]
                if v < dp[mask]:
                    dp[mask], choice[mask] = v, i
        if dp[full] == math.inf:
            raise ValueError("No feasible clearing order (check the table-stack 'below' links).")
        out, mask = [], full
        while mask:
            i = choice[mask]
            out.append(i)
            mask ^= 1 << i
        return out

    def _greedy(self, objs, scene, index) -> list[int]:
        mask, out = (1 << len(objs)) - 1, []
        while mask:
            cands = [i for i in range(len(objs)) if mask >> i & 1 and pickable(i, mask, objs, index)]
            i = min(cands, key=lambda k: self._cost(k, mask, objs, scene))
            out.append(i)
            mask ^= 1 << i
        return out

    def plan(self, objs: list[Instance], baskets: Baskets | None = None) -> list[Step]:
        """Full clearing plan with a destination slot/level per step (from the observed basket contents)."""
        baskets = baskets or Baskets()
        used = {b: set(s) for b, s in baskets.used_slots.items()}
        bowl_level = baskets.bowl_stack
        steps = []
        for i in self.order(objs):
            o = objs[i]
            basket = CATEGORY_BASKET[o.category]
            if o.category == "bowls":
                if bowl_level >= BOWL_STACK_CAP:
                    raise ValueError(f"Green basket bowl stack is full ({BOWL_STACK_CAP}).")
                steps.append(Step(o.name, o.category, basket, 0, bowl_level))
                bowl_level += 1
                continue
            if o.category == "trash":
                steps.append(Step(o.name, o.category, basket, 0, 0))
                continue
            free = [k for k in range(len(SLOTS[basket])) if k not in used[basket]]
            if not free:
                raise ValueError(f"{basket} has no free slot for {o.name}.")
            # Fill slots nearest the robot first so later places do not reach over placed objects.
            slot = min(free, key=lambda k: (SLOTS[basket][k][1], SLOTS[basket][k][0]))
            used[basket].add(slot)
            steps.append(Step(o.name, o.category, basket, slot, 0))
        return steps
