"""CPU-only Color16 proposal. No Isaac imports or official scene changes."""

from dataclasses import dataclass
import importlib.util
from itertools import combinations, product
from functools import lru_cache
from pathlib import Path
import math
import os
import random
import sys
from color16.controller import Item

# Load the same pure geometry checks as tests/test_v2_layout.py without Isaac.
_path = (
    Path(os.environ.get("PHYSICALAI_REPO_ROOT", str(Path(__file__).resolve().parents[3])))
    / "packages/simulator/src/simulator/tasks/tableware_sorting_multi/layout.py"
)
_spec = importlib.util.spec_from_file_location("_color16_reference_geometry", _path)
L = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = L
_spec.loader.exec_module(L)

# Proposed basket centres in environment coordinates; positive y is away from the robot.
def basket_layout(profile):
    offset = {"original": 0.0, "wider": 0.050, "farther": 0.050}[profile]
    forward = 0.020 if profile == "farther" else 0.0
    bins = {"green": (6.76 - offset, 2.685, 0.330, 0.170),
            "red": (7.18 + offset, 2.685 + forward, 0.450, 0.290)}
    slots = {"slot/black/0": (6.682 - offset, 2.685),
             "slot/gray/0": (6.838 - offset, 2.685)}
    for color, y in (("orange", 2.753), ("white", 2.617)):
        for j in range(4):
            slots[f"slot/{color}/{j}"] = (7.18 + (j - 1.5) * 0.106 + offset, y + forward)
    return bins, slots


BASKET_PROFILE = os.environ.get("COLOR16_BASKETS", "original")
BINS, SLOTS = basket_layout(BASKET_PROFILE)


@dataclass(frozen=True)
class Scene:
    rows: tuple

    def items(self):
        return tuple(
            Item(name, name.split("_")[0], x, y, k)
            for obj, x, y in self.rows
            for k, name in enumerate(obj.names)
        )

    def poses(self):
        return {
            o.uid: (o.x, o.y, L.TABLE_Z + L.BOWL_STACK_STEP * o.level, 0.0)
            for o in self.items()
        }

    def margin(self):
        return min(
            L.REACH_RADIUS
            - math.hypot(
                abs(x - L.ROBOT_XY[0]) + o.half_extents()[0],
                y - L.ROBOT_XY[1] + o.half_extents()[1],
            )
            for o, x, y in self.rows
        )

    def valid(self):
        boxes = [(x, y, *obj.half_extents()) for obj, x, y in self.rows]
        return (
            all(L.in_spawn_region(*b) for b in boxes)
            and not any(L._overlap(a, b) for a, b in combinations(boxes, 2))
            and L.visible_from_front(self.rows)
        )


# Validated anchor rows for additional columns, relative to the robot in x.
# Last cup is staggered toward the front camera. Never silently remove an item.
_EXTRA_ROWS = {
    3: ((-0.3309, -0.1926, -0.0543), (0.063, 0.1593, 0.2556, 0.3519), 0.000),
    4: ((-0.3479, -0.2096, -0.0713, 0.067), (0.1843, 0.2806, 0.3769), -0.016),
    5: ((-0.32475, -0.18645, -0.04815, 0.09015, 0.22845), (0.34575,), 0.004),
    6: ((-0.34575, -0.20745, -0.06915, 0.06915, 0.20745, 0.34575), (), -0.016),
}


def partitions(n):
    """All same-colour stack-height multisets, including all singletons."""
    if type(n) is not int or not 0 <= n <= 4:
        raise ValueError("invalid bowl count")
    if not n:
        return ((),)
    return tuple(
        (size,) + rest
        for size in range(n, 0, -1)
        for rest in partitions(n - size)
        if not rest or rest[0] <= size
    )


def _capacity(columns):
    if columns <= 2:
        return 8
    return 1 + len(_EXTRA_ROWS[columns][1]) if columns in _EXTRA_ROWS else -1


def source_options(black, gray, orange, white):
    """Backward-compatible single-colour height specifications."""
    for left in partitions(black):
        for right in partitions(gray):
            if orange + white <= _capacity(len(left) + len(right)):
                yield left, right


_COLOURS = ("black", "gray")
_COLUMNS = tuple(c for n in range(1, 5) for c in product(_COLOURS, repeat=n))


@lru_cache(None)
def _columns(black, gray, start=0):
    """Enumerate unordered columns once. Order inside each column is bottom to top."""
    if not (black or gray):
        return ((),)
    result = []
    for i in range(start, len(_COLUMNS)):
        col = _COLUMNS[i]
        b, g = black - col.count("black"), gray - col.count("gray")
        if min(b, g) >= 0:
            result.extend((col,) + rest for rest in _columns(b, g, i))
    return tuple(result)


def column_options(black, gray, orange, white):
    if any(type(n) is not int or not 0 <= n <= 4 for n in (black, gray, orange, white)):
        raise ValueError("invalid colour count")
    return tuple(
        cols for cols in _columns(black, gray) if orange + white <= _capacity(len(cols))
    )


def _source_columns(counts, stacks, rng):
    if stacks == "varied":
        specs = rng.choice(column_options(*counts))
    elif isinstance(stacks, dict):
        if set(stacks) != {"columns"} or not isinstance(
            stacks["columns"], (list, tuple)
        ):
            raise ValueError("expected bottom-to-top columns")
        specs = stacks["columns"]
    else:
        if stacks is None:
            stacks = tuple((n,) if n else () for n in counts[:2])
        if not isinstance(stacks, (list, tuple)) or len(stacks) != 2:
            raise ValueError("expected black and gray stack heights")
        specs = []
        for sizes, color in zip(stacks, _COLOURS):
            if not isinstance(sizes, (list, tuple)) or any(
                type(k) is not int or not 1 <= k <= 4 for k in sizes
            ):
                raise ValueError("invalid stack heights")
            specs.extend((color,) * k for k in sizes)
    columns = []
    used = dict.fromkeys(_COLOURS, 0)
    for spec in specs:
        if not isinstance(spec, (tuple, list)) or not 1 <= len(spec) <= 4:
            raise ValueError("expected one to four bowls per column")
        names = []
        for color in spec:
            if color not in _COLOURS:
                raise ValueError("unknown bowl colour")
            names.append(f"{color}_{used[color]}")
            used[color] += 1
        columns.append(L.Item("bowls", tuple(names)))
    if tuple(used.values()) != counts[:2]:
        raise ValueError("stack heights must match colour count")
    return columns


def _max_x_for(hx, hy, y, margin=0.0042):
    fy = y - L.ROBOT_XY[1] + hy
    r = L.REACH_RADIUS - margin
    if fy >= r:
        return -1.0
    return min(
        L.TABLE_X[1] - L.TABLE_MARGIN - hx - L.ROBOT_XY[0],
        math.sqrt(r * r - fy * fy) - hx,
    )


def _max_y_for(hx, hy, x, margin=0.0042):
    fx = abs(x - L.ROBOT_XY[0]) + hx
    r = L.REACH_RADIUS - margin
    if fx >= r:
        return -1.0
    return L.ROBOT_XY[1] + math.sqrt(r * r - fx * fx) - hy


def _sample_random_2d(items, rng):
    """True 2D free-space sequential placement inside the reachable, front-visible zone."""
    if len(items) > 7:
        return None
    for _ in range(45):
        order = list(items)
        rng.shuffle(order)
        order.sort(key=lambda it: -it.half_extents()[0])
        placed, rects = [], []
        for it in order:
            hx, hy = it.half_extents()
            for _ in range(90):
                y = rng.uniform(
                    L.SPAWN_Y_MIN + hy + 0.001,
                    L.ROBOT_XY[1] + L.REACH_RADIUS - hy - 0.005,
                )
                mx = _max_x_for(hx, hy, y)
                if mx <= 0:
                    continue
                x = L.ROBOT_XY[0] + rng.uniform(-mx, mx)
                if any(L._overlap((x, y, hx, hy), r) for r in rects):
                    continue
                placed.append((it, x, y))
                rects.append((x, y, hx, hy))
                break
            else:
                break
        if len(placed) == len(items):
            sc = Scene(tuple(placed))
            if sc.valid() and sc.margin() >= 0.004:
                return sc
    return None


def _sample_intermixed(items, rng):
    """Randomly intermixed bowls/cups across the back arc plus 0-2 staggered front items."""
    gap = L.SPAWN_CLEARANCE + 0.0005
    for attempt in range(260):
        order = list(items)
        rng.shuffle(order)
        total_w = sum(2 * it.half_extents()[0] for it in order) + gap * max(0, len(order) - 1)
        cup_idxs = [i for i, it in enumerate(order) if it.category == "cups"]
        short_idxs = [i for i, it in enumerate(order) if len(it.names) == 1]
        # Prefer staggering 1-2 cups to the front arc whenever the back row gets crowded
        # (>0.74 m) so opening Franka fingers keep generous clearance around bowl rims.
        k_min = 0 if total_w <= 0.74 else (1 if total_w <= 0.94 else 2)
        if k_min > len(short_idxs):
            k_min = len(short_idxs)
        k_choices = [k for k in (k_min, min(2, k_min + 1)) if k <= len(short_idxs)]
        k_front = rng.choice(k_choices) if (k_choices and attempt < 140) else k_min
        cand_front = cup_idxs if len(cup_idxs) >= k_front else short_idxs
        if len(cand_front) < k_front:
            continue
        front_set = set(rng.sample(cand_front, k_front))
        back_items = [it for i, it in enumerate(order) if i not in front_set]
        front_items = [it for i, it in enumerate(order) if i in front_set]

        placed = []
        if back_items:
            y_base = L.SPAWN_Y_MIN + 0.0004
            need = sum(2 * it.half_extents()[0] for it in back_items) + gap * max(0, len(back_items) - 1)
            if need > 0.80 and len(back_items) >= 3:
                for end_idx in (0, -1):
                    if back_items[end_idx].category != "cups":
                        cup_pos = [
                            i for i in range(1, len(back_items) - 1)
                            if back_items[i].category == "cups"
                        ]
                        if cup_pos:
                            j = rng.choice(cup_pos)
                            back_items[end_idx], back_items[j] = back_items[j], back_items[end_idx]
            hx0, hy0 = back_items[0].half_extents()
            hx1, hy1 = back_items[-1].half_extents()
            mx0 = _max_x_for(hx0, hy0, y_base + hy0)
            mx1 = _max_x_for(hx1, hy1, y_base + hy1)
            if mx0 <= 0 or mx1 <= 0:
                continue
            x_outer_l = L.ROBOT_XY[0] - mx0 - hx0
            x_outer_r = L.ROBOT_XY[0] + mx1 + hx1
            slack = (x_outer_r - x_outer_l) - need
            if slack < 0:
                continue
            weights = [rng.random() + 0.05 for _ in range(len(back_items) + 1)]
            wsum = sum(weights)
            extras = [slack * w / wsum for w in weights]
            cur = x_outer_l + extras[0]
            ok_back = True
            for idx, it in enumerate(back_items):
                hx, hy = it.half_extents()
                x = cur + hx
                y_lo = L.SPAWN_Y_MIN + hy + 0.0004
                y_hi_reach = _max_y_for(hx, hy, x)
                if y_hi_reach < y_lo:
                    ok_back = False
                    break
                max_dy = 0.0015 if (k_front > 0 and abs(x - L.ROBOT_XY[0]) < 0.25) else 0.035
                y_hi = min(y_hi_reach, y_lo + max_dy)
                y = rng.uniform(y_lo, y_hi) if attempt < 180 else y_lo
                placed.append((it, x, y))
                cur = x + hx + gap + extras[idx + 1]
            if not ok_back:
                continue

        rects = [(x, y, *it.half_extents()) for it, x, y in placed]
        ok_front = True
        for it in front_items:
            hx, hy = it.half_extents()
            cands = []
            for step in range(-28, 29):
                x = L.ROBOT_XY[0] + step * 0.006
                y_hi = _max_y_for(hx, hy, x, margin=0.0042)
                if y_hi < 3.040:
                    continue
                y_need = L.SPAWN_Y_MIN + hy + 0.0005
                for rx, ry, rhx, rhy in rects:
                    if abs(x - rx) < hx + rhx + L.SPAWN_CLEARANCE:
                        y_need = max(y_need, ry + rhy + L.SPAWN_CLEARANCE + hy + 0.0004)
                if y_need <= y_hi:
                    cands.append((x, y_need, y_hi))
            if not cands:
                ok_front = False
                break
            rng.shuffle(cands)
            chosen = False
            for x, y_lo, y_hi in cands:
                y = rng.uniform(y_lo, y_hi)
                if not any(L._overlap((x, y, hx, hy), r) for r in rects):
                    trial = placed + [(it, x, y)]
                    if L.visible_from_front(trial):
                        placed = trial
                        rects.append((x, y, hx, hy))
                        chosen = True
                        break
            if not chosen:
                ok_front = False
                break
        if not ok_front:
            continue
        sc = Scene(tuple(placed))
        if sc.valid() and sc.margin() >= 0.004:
            return sc
    return None


def sample(black, gray, orange, white, seed=42, *, stacks=None):
    counts = (black, gray, orange, white)
    if any(type(n) is not int or not 0 <= n <= 4 for n in counts) or not sum(counts):
        raise ValueError("expected 1–16 objects, 0–4 per colour")
    rng = random.Random(seed)
    columns = _source_columns(counts, stacks, rng)
    if len(columns) > 2:
        if len(columns) not in _EXTRA_ROWS:
            raise ValueError("no validated template for this many bowl columns")
        if orange + white > len(_EXTRA_ROWS[len(columns)][1]) + 1:
            raise ValueError("no validated template for requested columns and cups")

    names = [
        f"{color}_{i}"
        for color, n in zip(("orange", "white"), counts[2:])
        for i in range(n)
    ]
    all_items = list(columns) + [L.Item("cups", (name,)) for name in names]

    # Prefer genuine 2D free-space or intermixed random placement across the table.
    scene = _sample_random_2d(all_items, rng) or _sample_intermixed(all_items, rng)
    if scene is not None:
        return scene

    # Deterministic fallback to validated anchor templates for extreme dense packs.
    signs = [-1, 1]
    rng.shuffle(signs)
    if len(columns) <= 2:
        if not black and len(columns) == 1:
            signs.reverse()
        rows = [(o, 7 + sign * 0.266, 2.925) for o, sign in zip(columns, signs)]
        slots = [(7 + s * x, 2.919) for x in (0.049, 0.148, 0.384) for s in (-1, 1)]
        slots.extend([(6.912, 3.0455), (7.094, 3.0455)])
    else:
        bowl_x, cup_x, front_x = _EXTRA_ROWS[len(columns)]
        rng.shuffle(columns)
        rows = [(o, 7 + x, 2.9247) for o, x in zip(columns, bowl_x)]
        slots = [(7 + x, 2.9187) for x in cup_x] + [(7 + front_x, 3.057)]
    rng.shuffle(slots)
    rows.extend((L.Item("cups", (name,)), x, y) for name, (x, y) in zip(names, slots))
    for radius in (0.040, 0.015, 0.004, 0.001, 0.0):
        for _ in range(4 if radius else 1):
            scene = Scene(
                tuple(
                    (
                        o,
                        x + rng.uniform(-radius, radius),
                        y + rng.uniform(-radius, radius),
                    )
                    for o, x, y in rows
                )
            )
            if scene.valid() and scene.margin() >= 0.004:
                return scene
    raise RuntimeError(f"no valid layout for {counts}")
