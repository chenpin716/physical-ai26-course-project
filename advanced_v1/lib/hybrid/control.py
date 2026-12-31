"""Shared decisions for CPU demonstration and hybrid rollout adapters."""

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
import numpy as np
from camera import ADV45, optics, mouth
from color16.closed_loop import SwitchConfig
from color16.controller import Cue, cup_slot_columns
from color16.layout import SLOTS, L
from .motion import (
    LIMITS,
    STEP,
    Blocked,
    Load,
    blend,
    clear,
    fk,
    ik,
    route,
    scene_boxes,
)
from .vision import Guide, Reobserve, contact_candidates, cup_half_width

GRIP = SwitchConfig()
TURN_WEIGHT = 0.10  # metres per radian of peak joint travel
NEAR = {"align", "close", "lift", "lower", "release"}
PICK = {"approach", "align", "close", "lift"}


@dataclass(frozen=True)
class Leg:
    name: str
    path: np.ndarray
    grip: int
    load: Load | None

    @property
    def owner(self):
        return "policy" if self.name in NEAR else "planner"


@dataclass(frozen=True)
class Transfer:
    pick: Guide
    place: Cue
    legs: tuple
    boxes: tuple
    offset: float
    yaw: float

    def guide(self, tick, visible, *, held_uid=None):
        if (
            visible is None
            or visible.tick != tick
            or visible.profile != self.pick.profile
            or visible.uid != self.pick.cue.uid
        ):
            raise Reobserve("target not visible")
        if held_uid is not None:
            if held_uid != visible.uid or not visible.mask.any():
                raise Reobserve("held identity changed")
            # The original rim point is no longer on the table. Never repaint it.
            return Guide(tick, self.pick.cue, visible.mask, profile=self.pick.profile)
        x, y = np.rint(self.pick.point).astype(int)
        if not visible.mask[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3].any():
            raise Reobserve("rim moved")
        rim = ()
        if self.pick.rim:
            rim = mouth.center(visible)
            if (
                not visible.pickable
                or np.linalg.norm(np.subtract(self.pick.rim, rim)) > 0.004
            ):
                raise Reobserve("mouth moved or uncertain")
        return Guide(
            tick,
            self.pick.cue,
            visible.mask,
            self.pick.arcs,
            self.pick.point,
            self.pick.axis,
            self.pick.choice,
            self.pick.profile,
            rim,
        )


def vertical(q, start, stop, yaw, offset, *, reserve=False):
    points = np.linspace(start, stop, 1 + int(np.ceil(abs(stop[2] - start[2]) / 0.018)))
    paths = []
    for p in points[1:]:
        goal = ik(q, p, yaw, offset, reserve=reserve)
        paths.append(blend(q, goal)[1:])
        q = goal
    return np.vstack(paths)


def cup_exit_shift(item, boxes):
    """Make space away from the tight side of a row, without crossing a neighbour."""
    sides = {-1: np.inf, 1: np.inf}
    for box in boxes:
        dx, dy = np.array(box.center[:2]) - (item.est_x, item.est_y)
        if abs(dy) > box.half[1] + L.CUP_HALF[1] + 0.006:
            continue
        side = 1 if dx > 0 else -1
        sides[side] = min(sides[side], abs(dx) - box.half[0] - L.CUP_HALF[0])
    near = min(sides, key=sides.get)
    if sides[near] >= 0.009:
        return 0.0
    return -near * max(0.0, min(0.012, sides[-near] - 0.009))


def cup_exit(q, p, high, shift, yaw, offset, boxes, load):
    """Blend an outward departure into the lift, checking the whole swept load."""
    knots = [q]
    for dz in np.linspace(0, high - p[2], 1 + int(np.ceil((high - p[2]) / 0.018)))[1:]:
        point = p + [shift * min(dz / 0.030, 1.0), 0.0, dz]
        target = ik(knots[-1], point, yaw, offset, reserve=True)
        knots.extend(blend(knots[-1], target)[1:])
    path = np.array(knots)
    if not joint_reserve(path) or not clear(path, boxes, load):
        raise Blocked("blocked cup departure")
    return path[1:]


def joint_reserve(path):
    return bool(((path >= LIMITS[:, 0] + STEP) & (path <= LIMITS[:, 1] - STEP)).all())


def opening_moves(failed, boxes, targets):
    """Forecast which single removal clears a failed descent. Never execute it."""
    from camera.compact import carry_obstacles

    by_id = {t.uid: t for t in targets}
    for box in boxes:
        item = by_id.get(box.tag)
        if item is None or not item.pickable:
            continue
        remaining = carry_obstacles(boxes, item)
        for path, load in failed:
            if clear(path, remaining, load):
                yield item.uid
                break


def assemble(ep, targets, slots, q, tick, *, excluded=(), compact=False, unlock=None):
    """Preflight the exact selected grasp through release and upright withdrawal."""
    cue = ep.cue()
    if cue is None or ep.held or any(t.tick != tick for t in targets):
        raise Reobserve("expected active pick")
    matches = [t for t in targets if t.uid == cue.uid]
    if len(matches) != 1:
        raise Reobserve("target missing")
    obj = matches[0]
    if obj.profile == ADV45:
        optics(ADV45).check_arm(q)
    if not obj.pickable:
        raise Reobserve("uncertain stack count")
    cup = obj.kind == "cup"
    offset = 0.081 if cup else 0.087
    if compact:
        from camera.compact import (
            basket_reserve,
            cup_supported,
            length,
            shorten,
            carry_obstacles,
        )

        if obj.profile != ADV45:
            raise Reobserve("compact transfer requires Adv45")
    boxes = tuple(scene_boxes(targets, slots, cue.uid, cue.slot, compact=compact))
    transit = tuple(scene_boxes(targets, slots, compact=compact))
    place = Cue(
        "Stack the bowl." if cue.level else f"Place the {obj.kind}.",
        ep.placed[obj.color][-1] if cue.level else cue.slot,
        cue.uid,
        cue.slot,
        cue.level,
    )
    if len(slots.get(obj.color, [])) != len(ep.placed.get(obj.color, [])):
        raise Reobserve("slot history mismatch")
    _, r, _ = fk(q)
    prev = np.arctan2(r[0, 1, 0], r[0, 0, 0])
    width = cup_half_width(obj, targets) if cup and slots.get(obj.color) else 0.056
    lift_width = cup_half_width(obj, targets) if cup and len(targets) > 1 else 0.056
    if compact and cup:
        width = lift_width = L.CUP_HALF[0] if cup_supported(obj) else 0.056
    if compact:
        pending = {**slots, obj.color: [*slots.get(obj.color, []), cue.slot]}
        outbound = scene_boxes(targets, pending, compact=True)
        corridor = carry_obstacles(transit, obj)
        if not cup:
            landing = basket_reserve(boxes)
    shift = (
        cup_exit_shift(obj, boxes)
        if compact and cup and lift_width == L.CUP_HALF[0]
        else 0.0
    )
    best = None
    best_cost = float("inf")
    accepted = 0
    failures = Counter()
    failed = []
    options = list(contact_candidates(tick, cue, obj, targets, slots, prev, excluded))
    for guide, p, angle, flip in [
        (g, p, a, f) for f in (False, True) for g, p, a in options
    ]:
        if compact and not cup and obj.est_level == 0:
            # Reserve floor clearance for the 55 mm shell at a 54 mm rim.
            p = p + np.array([0.0, 0.0, 0.002])
        # A half turn preserves the finger axis but reverses the load offset.
        yaw = prev + (angle - prev + np.pi / 2) % np.pi - np.pi / 2
        if flip:
            yaw += np.pi if yaw <= prev else -np.pi
        load = Load(
            cup,
            1 if np.cos(angle - yaw) > 0 else -1,
            compact=compact,
            tapered=not cup and obj.profile == ADV45 and (obj.est_level > 0 or compact),
        )
        # Keep the selected physical rim side at the reserved slot.
        lift_load = (
            Load(cup, load.side, lift_width, yaw, compact=compact)
            if lift_width < 0.056
            else load
        )
        release_load = (
            Load(cup, load.side, width, yaw, compact=compact) if width < 0.056 else load
        )
        if cup and compact:
            load = lift_load
        drop = np.r_[
            SLOTS[cue.slot],
            L.BASKET_FLOOR_Z
            + (0.097 if cup else 0.054)
            + cue.level * L.BOWL_STACK_STEP
            + 0.013,
        ]
        drop[:2] += p[:2] - [obj.est_x, obj.est_y]
        high = max(p[2], drop[2]) + 0.135
        a, b = p.copy(), drop.copy()
        a[2] = b[2] = high
        try:
            top = ik(q, a, yaw, offset, reserve=compact)
            down = vertical(top, a, p, yaw, offset, reserve=compact)
            dest = ik(top, b, yaw, offset, reserve=compact)
            lower = vertical(dest, b, drop, yaw, offset, reserve=compact)
            if not clear(down, boxes, lift_load):
                if unlock is not None:
                    failed.append((down, lift_load))
                raise Blocked("pick sweep")
            if not clear(lower, boxes, release_load):
                # At the bottom of an empty basket the outer finger can clip
                # the rim. Keep the same slot and try a 9 mm higher release.
                if cup or cue.level or obj.profile != ADV45:
                    raise Blocked("place sweep")
                if not clear(
                    lower, [o for o in boxes if o.tag != "green"], release_load
                ):
                    raise Blocked("place sweep")
                drop[2] += 0.009
                lower = vertical(dest, b, drop, yaw, offset, reserve=compact)
                if not clear(lower, boxes, release_load):
                    raise Blocked("place sweep")
            if compact and not cup and not clear(lower, landing, release_load):
                # Only raise a first bowl over a tight rim. Never move the slot
                # or change the release height for a nested bowl.
                if cue.level:
                    raise Blocked("basket tracking reserve")
                drop[2] += 0.0045
                lower = vertical(dest, b, drop, yaw, offset, reserve=True)
                if not clear(lower, landing, release_load):
                    raise Blocked("basket tracking reserve")
            up = np.vstack([top, down])[-2::-1]
            out = np.vstack([dest, lower])[-2::-1]
            approach = route(q, top, transit)
            if shift:
                up = cup_exit(
                    down[-1], p, high, shift, yaw, offset, corridor, lift_load
                )
            carry = route(up[-1], dest, boxes, load)
            legs = (
                Leg("approach", approach, 1, None),
                Leg("align", down, 1, None),
                Leg("close", np.repeat(down[-1:], 6, 0), -1, None),
                Leg("lift", up, -1, lift_load),
                Leg("carry", carry, -1, load),
                Leg("lower", lower, -1, release_load),
                Leg("release", np.repeat(lower[-1:], 6, 0), 1, None),
                Leg("retreat", out, 1, None),
            )
            if any(max(abs(u.path[-1] - v.path[0])) > STEP for u, v in pairwise(legs)):
                raise Blocked("joint discontinuity")
            plan = Transfer(guide, place, legs, boxes, offset, yaw)
            if not compact:
                return plan
            short = shorten(plan, q, transit, outbound, corridor=corridor)
            path = np.vstack([q, *(leg.path for leg in short.legs)])
            # Keep one tracking step inside hard stops, including float32 commands.
            if not joint_reserve(path):
                raise Blocked("insufficient joint reserve")
            xyz, r, _ = fk(path)
            tcp = xyz[:, -1] + offset * r[:, :, 2]
            travel = np.linalg.norm(np.diff(tcp, axis=0), axis=1).sum()
            cost = travel + TURN_WEIGHT * length(path)
            if cost < best_cost:
                best, best_cost = plan, cost
            accepted += 1
            if accepted >= 8:
                break
        except Blocked as exc:
            failures[str(exc)] += 1
    if best is not None:
        return best
    if failed:
        unlock.update(opening_moves(failed, boxes, targets))
    reason = ", ".join(f"{cause} x{n}" for cause, n in failures.most_common())
    raise Reobserve(reason or "no supported rim")


@dataclass(frozen=True)
class Evidence:
    # External signals must come from current RGB and proprioception only.
    tick: int
    q: np.ndarray
    held_uid: str | None = None
    placed: tuple | None = None  # observed uid, slot, level
    stable: bool = False
    scene: int = 0
    disturbed: bool = False


class Hybrid:
    """One transfer. The caller must rediscover the scene after retreat or failure."""

    def __init__(self, ep, plan, reset, *, demo=False, scene=0):
        self.ep, self.plan, self.reset, self.demo = ep, plan, reset, demo
        self.index = self.step = self.stable = 0
        self.tick = -1
        self.scene = scene
        self.boxes = plan.boxes
        self.failure = None
        self.events = []
        self.predictions = []
        self.reset()

    @property
    def leg(self):
        return self.plan.legs[self.index] if self.index < len(self.plan.legs) else None

    def stop(self, reason):
        self.failure = reason
        self.reset()
        raise Reobserve(reason)

    def advance(
        self, obs, *, policy=None, guide=None, front=None, wrist=None, boxes=None
    ):
        """One pre-action observation. No guessed fallback on blocked/missing evidence."""
        if self.failure or self.leg is None:
            raise Reobserve("transfer inactive")
        q = np.asarray(obs.q)
        if (
            q.shape != (9,)
            or not np.isfinite(q).all()
            or obs.disturbed
            or (self.tick >= 0 and self.tick + 1 != obs.tick)
        ):
            self.stop("invalid observation or disturbance")
        self.tick = obs.tick
        if obs.scene != self.scene:
            if boxes is None:
                self.stop("scene change requires new obstacles")
            self.boxes = tuple(boxes)
            if any(
                not clear(
                    leg.path[
                        min(self.step, len(leg.path) - 1) if leg is self.leg else 0 :
                    ],
                    self.boxes,
                    leg.load,
                )
                for leg in self.plan.legs[self.index :]
            ):
                self.stop("route invalidated")
            self.scene = obs.scene
            self.reset()
        leg = self.leg
        uid = self.plan.pick.cue.uid
        width = q[7:].sum()
        if obs.held_uid not in (None, uid) or not 0 <= width <= 0.09:
            self.stop("wrong object or invalid grip")
        if leg.load and (
            obs.held_uid != uid
            or not GRIP.grip_empty_min_m < width < GRIP.grip_closed_max_m
        ):
            if self.ep.held and obs.held_uid is None:
                self.ep.dropped()
            self.stop("lost hold")
        if leg.name in ("approach", "align", "retreat") and (
            width < GRIP.grip_open_min_m or obs.held_uid
        ):
            self.stop("gripper not empty")
        complete = self.step == len(leg.path)
        if not self.demo and leg.owner == "policy":
            # Policy chooses the actual contact time. Never consume expert actions.
            complete = False
            if self.step > 2 * len(leg.path) + 12:
                self.stop("near skill timeout")
            if leg.name in ("close", "release"):
                confirmed = (
                    (
                        obs.held_uid == uid
                        and GRIP.grip_empty_min_m < width < GRIP.grip_closed_max_m
                    )
                    if leg.name == "close"
                    else (
                        width >= GRIP.grip_open_min_m
                        and obs.stable
                        and obs.placed is not None
                        and not obs.held_uid
                    )
                )
                self.stable = self.stable + 1 if confirmed else 0
                complete = self.stable >= 3
            if leg.name == "lift":
                complete = max(abs(q[:7] - leg.path[-1])) < 0.025
        if complete:
            if np.max(abs(q[:7] - leg.path[-1])) > 0.045:
                self.stop("handoff discontinuity")
            if leg.name == "close" and (
                obs.held_uid != uid
                or not GRIP.grip_empty_min_m < width < GRIP.grip_closed_max_m
            ):
                self.stop("unconfirmed closure")
            if leg.name == "lift":
                self.ep.confirm_pick(uid)
                if self.ep.cue() != self.plan.place:
                    self.stop("reservation changed")
            if leg.name == "release":
                c = self.ep.cue()
                if (
                    obs.placed != (uid, c.slot, c.level)
                    or not obs.stable
                    or width < GRIP.grip_open_min_m
                    or obs.held_uid
                ):
                    self.stop("unconfirmed placement")
                self.ep.confirm_place(*obs.placed, True)
            self.index += 1
            self.step = self.stable = 0
            if self.leg is None or self.leg.owner != leg.owner:
                self.reset()
            if self.leg is None:
                return None
            leg = self.leg
        if leg.owner == "policy" and not self.demo:
            if policy is None or guide is None or front is None or wrist is None:
                self.stop("policy evidence missing")
            try:
                if (
                    leg.name in PICK
                    and obs.held_uid
                    and (guide.choice is not None or guide.point)
                ):
                    raise Reobserve("stale source point after closure")
                if (
                    leg.name in PICK
                    and not obs.held_uid
                    and (
                        guide.choice != self.plan.pick.choice
                        or guide.point != self.plan.pick.point
                    )
                ):
                    raise Reobserve("grasp changed")
                if guide.profile != self.plan.pick.profile:
                    raise Reobserve("wrong front camera")
                view = guide.render(front, obs.tick, self.ep.cue())
                raw = policy(
                    front=view,
                    wrist=wrist,
                    joint_pos=q,
                    task_description=self.ep.cue().text,
                )
                # Optional ranking adapter supplies both raw and selected actions.
                if isinstance(raw, tuple) and len(raw) == 2:
                    first, selected = raw
                else:
                    first = selected = raw
                action = np.array(selected, float)
                self.predictions.append(
                    dict(
                        tick=obs.tick,
                        phase=leg.name,
                        state=q.copy(),
                        first=np.array(first, float),
                        selected=action.copy(),
                        executed=None,
                    )
                )
            except Exception as exc:
                self.stop(f"policy input unavailable: {exc}")
        else:
            action = np.r_[leg.path[self.step], leg.grip]
        if (
            action.shape != (8,)
            or not np.isfinite(action).all()
            or max(abs(action[:7] - q[:7])) > STEP + 0.002
        ):
            self.stop("action discontinuity")
        if (
            not self.demo
            and leg.name in ("align", "lower")
            and action[7] * leg.grip < 0
        ):
            if max(abs(q[:7] - leg.path[-1])) > 0.045:
                self.stop("premature gripper transition")
            self.index += 1
            self.step = self.stable = 0
            leg = self.leg
        if action[7] * leg.grip <= 0 or not clear(
            np.vstack((q[:7], action[:7])), self.boxes, leg.load
        ):
            self.stop("blocked action or wrong gripper transition")
        if leg.owner == "policy" and not self.demo:
            self.predictions[-1]["executed"] = action.astype(np.float32)
        self.events.append(
            (obs.tick, leg.name, leg.owner, self.ep.revision, action.copy())
        )
        self.step += 1
        return action.astype(np.float32)


def select_transfer(
    targets, q, tick, placed, slots, *, compact=False, trace=None, defer=()
):
    """Reserve the first feasible DP choice using confirmed occupancy only."""
    from .vision import dispatch

    ep = dispatch(targets, placed, defer_order=compact)
    # Visibility can change after a transfer. Prefer the canonical order
    # but never reserve a previously occupied column a second time.

    for color, cols in ep.cup_columns.items():
        used = slots.get(color, [])
        taken = tuple(i for i in range(4) if f"slot/{color}/{i}" in used)
        if len(taken) != len(used) or len(used) != len(placed.get(color, [])):
            raise Reobserve("invalid slot history")
        order = tuple(dict.fromkeys((*cols, *cup_slot_columns(color, 4))))
        ep.cup_columns[color] = taken + tuple(i for i in order if i not in taken)
    ep.white_slots = ep.cup_columns["white"]
    queue = list(ep.queue)
    if compact:
        from .ordering import travel_queue

        queue = travel_queue(ep, targets, fk(q)[0][0, -1, :2])
    blocked = []
    pending = [o for o in queue if o.uid not in defer]
    blocked.extend((o.uid, "online path blocked") for o in queue if o.uid in defer)
    unlock = Counter()
    while pending:
        if compact:
            pending.sort(key=lambda o: (-unlock[o.uid], queue.index(o)))
        item = pending.pop(0)
        # Explicitly retain every unselected obstacle, even when deferring its pick.
        ep.queue = [item] + [other for other in queue if other != item]
        try:
            plan = assemble(
                ep,
                targets,
                slots,
                q,
                tick,
                compact=compact,
                unlock=unlock if compact else None,
            )
        except Reobserve as exc:
            blocked.append((item.uid, str(exc)))
            continue
        if trace is not None:
            trace.update(
                candidates=[o.uid for o in queue],
                openings=dict(unlock),
                chosen=item.uid,
            )
        return ep, plan, blocked
    raise Reobserve(str(blocked))


class Coordinator:
    """Keep reservations and confirmed occupancy separate across RGB rescans."""

    def __init__(self):
        self.placed = {}
        self.slots = {}
        self.active = None
        self.last_tick = -1

    def reserve(self, targets, q, tick, reset, *, demo=False):
        if self.active is not None or tick <= self.last_tick:
            raise Reobserve("release previous reservation and rescan")
        self.last_tick = tick
        ep, plan, blocked = select_transfer(targets, q, tick, self.placed, self.slots)
        self.active = Hybrid(ep, plan, reset, demo=demo)
        return self.active, blocked

    def finish(self):
        h = self.active
        if h is None or (not h.failure and h.leg is not None):
            raise Reobserve("transfer pending")
        c = h.plan.place
        color = c.slot.split("/")[1]
        if c.uid in h.ep.placed.get(color, []):
            self.placed = h.ep.placed
            self.slots.setdefault(color, []).append(c.slot)
        self.active = None
        if h.failure:
            raise Reobserve("stop and reassess held object, occupancy and scene")
