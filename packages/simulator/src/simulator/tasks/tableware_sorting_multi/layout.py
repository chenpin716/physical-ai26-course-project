"""V2 multi-instance tableware layout: geometry constants and a variable-count spawn sampler.

Pure Python (no Isaac imports) so it can be unit-tested and capacity-studied on the CPU.
V1 (``simulator.tasks.tableware_sorting``) is untouched; shapes reuse its measured footprints.

Scene (env-local metres, same robot/table/camera as V1):
  - Dining table top: x 6.464-7.536, y 2.513-4.487, z 0.7092 (dining_table.usd bbox, rotated -90 deg).
  - Three equal 260 x 225 mm baskets side by side in front of the robot (capacity >= 4 objects each).
  - Trash bin on the floor beside the table (rim level with the table top); objects are dropped in.
  - Up to ``MAX_PER_CATEGORY`` instances per category; bowls may spawn pre-stacked on the table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random

TABLE_Z = 0.7092
TABLE_X = (6.464, 7.536)
TABLE_Y = (2.513, 4.487)
ROBOT_XY = (7.0, 2.4)
FRONT_POSITION = (7.05, 4.77904, 1.16108)

CATEGORIES = ("bowls", "cups", "cutlery")
MAX_PER_CATEGORY = 4
CATEGORY_TO_BASKET = {"bowls": "green_basket", "cups": "red_basket", "cutlery": "white_basket"}
BASKET_SIZE = (0.260, 0.225, 0.050)
BASKET_POSITIONS = {"green_basket": (6.72, 2.72), "white_basket": (7.0, 2.72), "red_basket": (7.28, 2.72)}
BASKET_FLOOR_Z = TABLE_Z + 0.006
BOWL_STACK_STEP = 0.034  # V1 contact-smoke-tested nested root separation
# Basket-local slot centres, filled in order. Bowls nest on the centre; cups 2 x 2. Cutlery lies along X:
# the ~20 cm palm spans the basket depth, so only two rows fit and utensils 3-4 pile on top (user-approved).
BASKET_SLOTS = {
    "green_basket": ((0.0, 0.0),),
    "red_basket": ((-0.060, -0.048), (0.060, -0.048), (-0.060, 0.048), (0.060, 0.048)),
    "white_basket": ((0.0, -0.014), (0.0, 0.014), (0.0, -0.004), (0.0, 0.004)),
}
# Trash bin (later stage): floor-standing cylinder beside the table's right front corner, rim at the table top.
TRASH_BIN_XY = (7.66, 2.52)
TRASH_BIN_RADIUS = 0.12
TRASH_BIN_RIM_Z = TABLE_Z

# Spawn region: in front of the baskets, on the table, inside the top-down reach of the arm.
SPAWN_Y_MIN = BASKET_POSITIONS["white_basket"][1] + BASKET_SIZE[1] / 2 + 0.030
REACH_RADIUS = 0.72  # V1 spawns reach 0.716 m from the base; beyond is unverified for top-down grasps
# FSM smoke 2026-12-13: bowls within ~6 cm of the side edges were pushed off by the opening fingers.
TABLE_MARGIN = 0.080
# Cutlery keeps V1's validated near limit: with fingers opening along Y the ~20 cm palm otherwise lands on
# the 225 mm-deep basket's front rim (FSM smoke: cutlery Pick stalls at y < 2.92).
CUTLERY_Y_MIN = 2.895
SPAWN_CLEARANCE = 0.014  # V1 _SPAWN_CLEARANCE

# Footprint half sizes (V1 measured): bowls are discs, cups include the handle, cutlery are rotated boxes.
BOWL_RADIUS = 0.062
CUP_HALF = (0.041, 0.056)
CUTLERY_HALF = {"knife": (0.084, 0.0125), "fork": (0.099, 0.0140)}
HEIGHT = {"bowls": 0.055, "cups": 0.093, "cutlery": 0.010}


@dataclass(frozen=True)
class Item:
    """One spawn footprint: a single object, or a bowl stack of ``len(names)`` bowls."""

    category: str
    names: tuple[str, ...]
    kind: str = ""  # cutlery: "knife" | "fork"
    yaw: float = 0.0

    def half_extents(self) -> tuple[float, float]:
        if self.category == "bowls":
            return BOWL_RADIUS, BOWL_RADIUS
        if self.category == "cups":
            return CUP_HALF
        hx, hy = CUTLERY_HALF[self.kind]
        c, s = abs(math.cos(self.yaw)), abs(math.sin(self.yaw))
        return c * hx + s * hy, s * hx + c * hy

    def height(self) -> float:
        return HEIGHT[self.category] + BOWL_STACK_STEP * (len(self.names) - 1)


@dataclass
class Layout:
    counts: dict[str, int]
    poses: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)  # name -> (x, y, z, yaw)
    stacks: list[tuple[str, ...]] = field(default_factory=list)  # bottom -> top
    kinds: dict[str, str] = field(default_factory=dict)  # cutlery name -> knife/fork


# Instance pools. USD assets are fixed at spawn time, so each cutlery instance has a fixed kind;
# activating the first k of (knife_0, fork_0, knife_1, fork_1) gives a mix. Unused instances park off-view.
INSTANCE_POOLS = {
    "bowls": tuple(f"bowl_{i}" for i in range(MAX_PER_CATEGORY)),
    "cups": tuple(f"cup_{i}" for i in range(MAX_PER_CATEGORY)),
    "cutlery": ("knife_0", "fork_0", "knife_1", "fork_1"),
}


def instance_names(category: str) -> tuple[str, ...]:
    return INSTANCE_POOLS[category]


def category_of(name: str) -> str:
    return next(c for c, pool in INSTANCE_POOLS.items() if name in pool)


def cutlery_kind(name: str) -> str:
    return name.split("_")[0]


def in_spawn_region(x: float, y: float, hx: float, hy: float, y_min: float = SPAWN_Y_MIN) -> bool:
    if not (TABLE_X[0] + TABLE_MARGIN + hx <= x <= TABLE_X[1] - TABLE_MARGIN - hx):
        return False
    if y - hy < y_min or y + hy > TABLE_Y[1] - TABLE_MARGIN:
        return False
    # Conservative reach: the farthest footprint corner must stay inside the radius.
    fx = abs(x - ROBOT_XY[0]) + hx
    fy = y - ROBOT_XY[1] + hy
    return math.hypot(fx, fy) <= REACH_RADIUS


def _overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    (x1, y1, hx1, hy1), (x2, y2, hx2, hy2) = a, b
    return abs(x1 - x2) < hx1 + hx2 + SPAWN_CLEARANCE and abs(y1 - y2) < hy1 + hy2 + SPAWN_CLEARANCE


def _ray_hits_box(point, box) -> bool:
    near, far = 0.0, 1.0
    for start, end, (lo, hi) in zip(point, FRONT_POSITION, box):
        d = end - start
        if abs(d) < 1e-8:
            if not lo <= start <= hi:
                return False
            continue
        t0, t1 = (lo - start) / d, (hi - start) / d
        near, far = max(near, min(t0, t1)), min(far, max(t0, t1))
        if near > far:
            return False
    return True


def visible_from_front(placed: list[tuple[Item, float, float]], min_frac: float = 0.4) -> bool:
    """Every item keeps >= ``min_frac`` of its sample points unblocked by taller items nearer the camera."""
    boxes = []
    for item, x, y in placed:
        if item.category != "cutlery":
            hx, hy = item.half_extents()
            boxes.append((item, ((x - hx, x + hx), (y - hy, y + hy), (TABLE_Z, TABLE_Z + item.height()))))
    for item, x, y in placed:
        if item.category == "cutlery":
            dx, dy = CUTLERY_HALF[item.kind][0] * math.cos(item.yaw), CUTLERY_HALF[item.kind][0] * math.sin(item.yaw)
            pts = [(x + k * dx, y + k * dy, TABLE_Z + 0.006) for k in (-0.8, -0.4, 0.0, 0.4, 0.8)]
        else:
            z = TABLE_Z + item.height() * 0.65
            pts = [(x - 0.02, y, z), (x, y, z), (x + 0.02, y, z)]
        seen = sum(not any(_ray_hits_box(p, box) for other, box in boxes if other is not item) for p in pts)
        if seen < math.ceil(min_frac * len(pts)):
            return False
    return True


def sample_counts(rng: random.Random, max_per_category: int = MAX_PER_CATEGORY) -> dict[str, int]:
    while True:
        counts = {c: rng.randint(0, max_per_category) for c in CATEGORIES}
        if sum(counts.values()) > 0:
            return counts


def make_items(rng: random.Random, counts: dict[str, int], stack_prob: float) -> tuple[list[Item], dict[str, str]]:
    items: list[Item] = []
    kinds: dict[str, str] = {}
    bowls = list(instance_names("bowls")[: counts.get("bowls", 0)])
    while bowls:
        # With probability stack_prob, the next 2..k bowls start as one table stack.
        if len(bowls) >= 2 and rng.random() < stack_prob:
            k = rng.randint(2, len(bowls))
            items.append(Item("bowls", tuple(bowls[:k])))
            bowls = bowls[k:]
        else:
            items.append(Item("bowls", (bowls.pop(0),)))
    for name in instance_names("cups")[: counts.get("cups", 0)]:
        items.append(Item("cups", (name,)))
    for name in instance_names("cutlery")[: counts.get("cutlery", 0)]:
        kinds[name] = cutlery_kind(name)
        items.append(Item("cutlery", (name,), kinds[name], rng.uniform(-math.pi, math.pi)))
    return items, kinds


def sample_layout(
    rng: random.Random,
    counts: dict[str, int],
    *,
    stack_prob: float = 0.5,
    tries_per_item: int = 300,
    restarts: int = 40,
) -> Layout | None:
    """Random sequential placement (largest first) with clearance, reach and front-camera visibility."""
    for _ in range(restarts):
        items, kinds = make_items(rng, counts, stack_prob)
        items.sort(key=lambda it: -it.half_extents()[0] * it.half_extents()[1])
        placed: list[tuple[Item, float, float]] = []
        rects: list[tuple[float, float, float, float]] = []
        for item in items:
            hx, hy = item.half_extents()
            y_min = CUTLERY_Y_MIN if item.category == "cutlery" else SPAWN_Y_MIN
            for _ in range(tries_per_item):
                x = rng.uniform(TABLE_X[0] + hx, TABLE_X[1] - hx)
                y = rng.uniform(y_min + hy, SPAWN_Y_MIN + REACH_RADIUS)
                if not in_spawn_region(x, y, hx, hy, y_min):
                    continue
                if any(_overlap((x, y, hx, hy), r) for r in rects):
                    continue
                placed.append((item, x, y))
                rects.append((x, y, hx, hy))
                break
            else:
                break
        if len(placed) == len(items) and visible_from_front(placed):
            layout = Layout(counts=dict(counts), kinds=kinds)
            for item, x, y in placed:
                for level, name in enumerate(item.names):
                    layout.poses[name] = (x, y, TABLE_Z + level * BOWL_STACK_STEP, item.yaw)
                if len(item.names) > 1:
                    layout.stacks.append(item.names)
            return layout
    return None
