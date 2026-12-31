"""Color16 research adapter. Caller provides tracked observations, never simulator IDs."""

from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np

from scripts.sadp.dp_planner import BitmaskDPPlanner, SceneObject
from color16.overlay import overlay

KINDS = {"black": "bowl", "gray": "bowl", "orange": "cup", "white": "cup"}


@dataclass(frozen=True)
class Item:
    uid: str
    color: str
    x: float
    y: float
    level: int = 0  # contiguous, bottom first, within each distinct source column

    @property
    def kind(self):
        return KINDS[self.color]


@dataclass(frozen=True)
class Cue:
    text: str
    target: str
    uid: str
    slot: str
    level: int


def plan(items, mode="dp", *, travel_weight=0.0):
    """Exact DP on reachable states. Only exposed tops count as physical obstacles."""
    items = tuple(sorted(items, key=lambda o: o.uid))
    if mode not in ("fixed", "dp") or len({o.uid for o in items}) != len(items):
        raise ValueError("unknown planner or duplicate ID")
    for o in items:
        if not o.uid or o.color not in KINDS or not all(map(math.isfinite, (o.x, o.y))):
            raise ValueError("invalid detection")
    above = [0] * len(items)
    for color in KINDS:
        if sum(o.color == color for o in items) > 4:
            raise ValueError("invalid count or stack")
    # Source columns are spatial. Colour determines only the destination column.
    columns = {}
    for i, o in enumerate(items):
        if type(o.level) is not int or (o.kind == "cup" and o.level != 0):
            raise ValueError("invalid object level")
        if o.kind == "bowl":
            columns.setdefault((o.x, o.y), []).append(i)
    for column in columns.values():
        if len(column) > 4 or sorted(items[i].level for i in column) != list(
            range(len(column))
        ):
            raise ValueError("invalid source column")
        for i in column:
            above[i] = sum(1 << j for j in column if items[j].level > items[i].level)
    geo = BitmaskDPPlanner()
    scene = [
        SceneObject(
            o.uid, o.x, o.y, 0.093 if o.kind == "cup" else 0.055 + 0.055 * o.level
        )
        for o in items
    ]
    # Basket centroids for optional retreat->next-pick hand-travel reduction (0=start, 1=green, 2=red).
    anchors = ((7.0, 2.75), (6.71, 2.685), (7.23, 2.705))
    item_bin = [1 if o.kind == "bowl" else 2 for o in items]

    @lru_cache(None)
    def solve(mask, prev_bin):
        if not mask:
            return 0.0, ()
        tops = [i for i, a in enumerate(above) if mask >> i & 1 and not a & mask]
        visible = sum(1 << i for i in tops)
        if mode == "fixed":
            tops = [
                min(
                    tops,
                    key=lambda i: (
                        -items[i].level,
                        math.hypot(items[i].x - 7, items[i].y - 2.4),
                        i,
                    ),
                )
            ]
        best = (math.inf, ())
        ax, ay = anchors[prev_bin]
        for i in tops:
            step = geo.step_cost(i, visible, scene)
            if travel_weight > 0.0:
                step += travel_weight * math.hypot(items[i].x - ax, items[i].y - ay)
                nxt = item_bin[i]
            else:
                nxt = 0
            cost, tail = solve(mask ^ (1 << i), nxt)
            best = min(best, (cost + step, (i,) + tail))
        return best

    result = solve((1 << len(items)) - 1, 0)[1]
    solve.cache_clear()
    return tuple(items[i] for i in result)


def cup_slot_columns(
    color: str,
    total_count: int,
    *,
    outer_white_first: bool = True,
    space_white_pair: bool = False,
    white_rightward: bool = True,
    full_row_outward: bool = False,
    orange_row_outward: bool = True,
) -> tuple[int, ...]:
    """Canonical cup slot column order shared by demonstration Episode and closed-loop inference.

    Training profile (`outer_white_first=True, space_white_pair=False, white_rightward=True,
    full_row_outward=False, orange_row_outward=True`):
      - white:  1->(3,), 2->(2, 3), 3->(1, 2, 3), 4->(0, 1, 2, 3)
      - orange: 1->(0,), 2->(0, 1), 3->(0, 1, 2), 4->(1, 0, 2, 3)
    """
    n = max(0, min(4, int(total_count)))
    if n == 0:
        return ()
    if color == "white":
        if full_row_outward and n == 4:
            return (1, 0, 2, 3)
        base = (3, 2, 1, 0) if outer_white_first else (0, 1, 2, 3)
        if space_white_pair and n == 2:
            base = (3, 1)
        chosen = base[:n]
        return tuple(sorted(chosen)) if white_rightward else chosen
    if color == "orange":
        if (full_row_outward or orange_row_outward) and n == 4:
            return (1, 0, 2, 3)
        return tuple(range(n))
    raise ValueError(f"unsupported cup color {color!r}")


class Episode:
    """One independent lane. Only confirmed placement commits occupancy."""

    def __init__(
        self, items, mode="dp", *, outer_white_first=False, space_white_pair=False, white_rightward=False, full_row_outward=False, orange_row_outward=False, travel_weight=0.0
    ):
        self.queue = list(plan(items, mode, travel_weight=travel_weight))
        self.cup_columns = {
            colour: cup_slot_columns(
                colour,
                sum(o.color == colour for o in self.queue),
                outer_white_first=outer_white_first,
                space_white_pair=space_white_pair,
                white_rightward=white_rightward,
                full_row_outward=full_row_outward,
                orange_row_outward=orange_row_outward,
            )
            for colour in ("white", "orange")
        }
        self.white_slots = self.cup_columns["white"]
        self.held = False
        self.placed = {}
        self.revision = 0

    def cue(self):
        if not self.queue:
            return None
        o = self.queue[0]
        cup = o.kind == "cup"
        used = self.placed.get(o.color, [])
        if cup:
            column = self.cup_columns[o.color][len(used)]
        else:
            column = 0
        slot = f"slot/{o.color}/{column}"
        level = 0 if cup else len(used)
        if not self.held:
            text, target = f"Pick the {o.kind}.", o.uid
        elif level:
            text, target = "Stack the bowl.", used[-1]
        else:
            text, target = f"Place the {o.kind}.", slot
        return Cue(text, target, o.uid, slot, level)

    def confirm_pick(self, observed_uid):
        if self.held or not self.queue or observed_uid != self.queue[0].uid:
            raise ValueError("pick mismatch")
        self.held = True
        self.revision += 1

    def confirm_place(self, observed_uid, slot, level, stable):
        c = self.cue()
        if (
            not self.held
            or not stable
            or (observed_uid, slot, level) != (c.uid, c.slot, c.level)
        ):
            raise ValueError("unconfirmed placement")
        o = self.queue.pop(0)
        self.placed.setdefault(o.color, []).append(o.uid)
        self.held = False
        self.revision += 1

    def dropped(self):
        if not self.held:
            raise ValueError("nothing held")
        self.held = False
        self.revision += 1


def frame(front, cue, masks, enabled=True):
    """Shared RGB transform for offline relabeling and inference."""
    if not enabled:
        return front.copy()
    if cue.target not in masks:
        raise ValueError(f"missing target {cue.target}")
    return overlay(front, masks[cue.target])


def policy_input(obs, episodes, masks, enabled=True):
    """Batched uint8 BHWC. Keep original wrist and joints; never forward mask metadata."""
    import torch

    src = obs["front"]
    if (
        src.dtype != torch.uint8
        or src.ndim != 4
        or len(src) != len(episodes)
        or len(src) != len(masks)
    ):
        raise ValueError("expected one BHWC uint8 frame and mask mapping per lane")
    cues = [e.cue() for e in episodes]
    if any(c is None for c in cues):
        raise ValueError("pass active lanes only")
    output = src
    if enabled:
        rgb = src.detach().cpu().numpy()
        output = torch.from_numpy(
            np.stack([frame(rgb[i], c, masks[i]) for i, c in enumerate(cues)])
        ).to(src.device)
    return {**obs, "front": output, "task_description": [c.text for c in cues]}


class PolicyBridge:
    """Invalidate cached action chunks for switched lanes, even when text repeats."""

    def __init__(self, policy):
        self.policy = policy
        self.previous = ()

    def prepare(self, obs, episodes, masks, enabled=True):
        batch = policy_input(obs, episodes, masks, enabled)
        keys = tuple((e, e.revision, e.cue(), enabled) for e in episodes)
        if len(keys) != len(self.previous):
            self.policy.reset()
        else:
            changed = [i for i, key in enumerate(keys) if key != self.previous[i]]
            if changed:
                self.policy.reset(changed)
        self.previous = keys
        return batch
