"""Push the teacher off target for a few ticks, then let it recover by itself.

The planner, guide masks and phase order keep the true target throughout. Only the
pose target inside get_action moves, so the recovery is the unmodified teacher.
Frames in [start, end) are wrong on purpose: record them, never train on them.
"""

import json
import math
import numpy as np

KINDS = ("hover", "low", "carry")
MAX_TICKS = 14
MAX_LOWER_TICKS = 6
REST = "rest"  # set down off-centre and left there, so later objects meet an imperfect basket
LOW_BAND = (0.045, 0.085)  # hand height above the grasp pose, metres
LOW_PLACE_BAND = (0.060, 0.115)  # hand height above landing pose during phase 5 lower, metres
LOW_CLEAR = 0.15  # nearest other object, metres
# Basket interior centres (env-local XY) so low-altitude pushes move safely away from outer basket walls.
_GREEN_CENTER = (6.710, 2.685)
_RED_CENTER = (7.230, 2.705)


def draw(seed, index, low=True, place_low=False):
    """One deterministic choice per transfer: a pick deviation, a carry/lower deviation, or neither.

    low=False turns "low" into "none": a push that close to the object made the teacher retry.
    place_low=True enables higher-rate carry deviations (including stacked bowls) plus low-altitude
    phase-5 (`lower`) corrective pushes right above the basket floor / stacked rim.
    """
    rng = np.random.default_rng([int(seed), int(index), 1222])
    kind = rng.choice(("hover", "low", "none"), p=(0.60, 0.20, 0.20))
    if kind == "low" and not low:
        kind = "none"
    angle = rng.uniform(-math.pi, math.pi)
    shift, turn = dict(hover=((0.015, 0.060), (15, 45)), low=((0.012, 0.025), (8, 20)), none=((0, 0), (0, 0)))[str(kind)]
    size = rng.uniform(*shift)
    plans = {}
    if kind != "none":
        plans[str(kind)] = dict(
            xy=(float(size * math.cos(angle)), float(size * math.sin(angle))),
            yaw=float(math.radians(rng.uniform(*turn)) * rng.choice((-1, 1))),
        )
    carry_p = 0.65 if place_low else 0.20
    if rng.random() < carry_p:
        angle, size = rng.uniform(-math.pi, math.pi), rng.uniform(0.014, 0.032) if place_low else rng.uniform(0.020, 0.045)
        plans["carry"] = dict(xy=(float(size * math.cos(angle)), float(size * math.sin(angle))), yaw=0.0)
    return plans


def draw_rest(seed, index, bowl):
    """Lasting offset of one set-down object in metres, or None.

    Bowls stay inside their half of the basket. Cups move mostly between the two rows, so
    neighbours keep 88 mm. The policy is off by 11 mm (bowls) and 17 mm (cups) in the median.
    """
    rng = np.random.default_rng([int(seed), int(index), 1223])
    if rng.random() >= (0.75 if bowl else 0.45):
        return None
    if bowl:
        angle, size = rng.uniform(-math.pi, math.pi), rng.uniform(0.008, 0.015)
        return float(size * math.cos(angle)), float(size * math.sin(angle))
    return float(rng.uniform(-0.008, 0.008)), float(rng.uniform(0.007, 0.014) * rng.choice((-1, 1)))


def deviating(expert, seed, out, low=True, rest=False, place_low=False):
    """Extend one configured teacher in place. Single lane only."""
    base = type(expert)

    class Deviating(base):
        def _begin(self):
            """Return the deviation to start now, if its window is open."""
            i, phase, step = int(self.index[0]), int(self.phase[0]), int(self.phase_steps[0])
            if i != self._planned:
                if place_low:
                    self._planned, self._pending = i, draw(seed, i, low=low, place_low=True)
                else:
                    self._planned, self._pending = i, draw(seed, i) if low else draw(seed, i, low=False)
            goal = getattr(self, "debug_pose_target", None)
            if goal is None or not self._pending:
                return None
            gap = goal[0] - self._last_hand[0]
            near = float(gap[:2].norm())
            if phase == 0 and step >= 6 and near < 0.025:
                kind = "hover"
            elif phase == 1 and step >= 1 and LOW_BAND[0] < -float(gap[2]) < LOW_BAND[1] and self._isolated():
                kind = "low"
            elif phase == 4 and step >= 3 and near < 0.060 and (place_low or int(self.support[0, i]) < 0):
                kind = "carry"
            elif phase == 5 and place_low and step >= 2 and int(self.support[0, i]) < 0 and LOW_PLACE_BAND[0] < -float(gap[2]) < LOW_PLACE_BAND[1] and near < 0.040:
                kind = "lower"
            else:
                return None
            move = self._pending.pop(kind, None)
            if move is not None and kind == "lower":
                # Keep low-altitude push oriented inward toward the basket centre (never into outer walls)
                sx, sy = float(self.slots[0, i, 0]), float(self.slots[0, i, 1])
                cx, cy = _GREEN_CENTER if sx < 6.95 else _RED_CENTER
                vx, vy = cx - sx, cy - sy
                dx, dy = move["xy"]
                if vx * dx + vy * dy < 0.0:
                    move = dict(move, xy=(-dx, -dy))
            return None if move is None else dict(move, kind=kind, index=i, start=int(self.env.tick), phase=phase)

        def _rest(self):
            """Move this object's own slot for the whole placement; end when the hand has let go."""
            i, phase = int(self.index[0]), int(self.phase[0])
            if self._resting is not None and (i != self._resting["index"] or phase not in (4, 5, 6)):
                move, self._resting = self._resting, None
                self.deviations.append(dict(move, end=int(self.env.tick)))
            if not rest or phase != 4 or i == self._rested:
                return
            self._rested = i
            plan = self.plans[0]
            slot, bowl = plan[i].place.slot, plan[i].place.text != "Place the cup."
            later = [t.place.slot for t in plan[i + 1 :]]
            useful = slot in later if bowl else any(s.startswith(("slot/orange", "slot/white")) for s in later)
            if int(self.support[0, i]) >= 0 or not useful:
                return
            xy = draw_rest(seed, i, bowl)
            if xy is not None:
                self.slots = self.slots.clone()
                self.slots[0, i] += self.slots.new_tensor(xy)
                self._pending.pop("carry", None)
                self._resting = dict(kind=REST, index=i, xy=xy, yaw=0.0, start=int(self.env.tick), phase=phase)

        def _isolated(self):
            frame = self.quality.previous
            obj = int(self.order[0, self.index[0]])
            others = [a for a in self.active_assets if a != obj]
            distance = np.linalg.norm(frame[others, :2] - frame[obj, :2], axis=1)
            # Bowls in the same stack move with the grasp axis, not beside it.
            return not ((distance > 0.03) & (distance < LOW_CLEAR)).any()

        def _finish(self):
            move, self._active = self._active, None
            move["end"] = int(self.env.tick)
            if move["end"] > move["start"]:
                self.deviations.append(move)

        def get_action(self, env):
            self._rest()
            if self._active is not None:
                gap = self.debug_pose_target[0] - self._last_hand[0]
                arrived = float(gap[:2].norm()) < 0.010 and float(self.pose_error[0, 1]) < 0.12
                cap = MAX_LOWER_TICKS if self._active["kind"] == "lower" else MAX_TICKS
                if (
                    arrived
                    or env.tick - self._active["start"] >= cap
                    or self.stalled >= 2
                    or int(self.phase[0]) != self._active["phase"]
                ):
                    self._finish()
            elif (move := self._begin()) is not None:
                self._active = move
            if self._active is None:
                return super().get_action(env)
            move = self._active
            k = int(self.index[0])
            keep = self._grasp_offset_xy, self._pick_yaw, self.slots, self.support
            shift = keep[0].new_tensor(move["xy"])
            if move["kind"] in ("carry", "lower"):
                sup = int(self.support[0, k])
                self.slots = keep[2].clone()
                if sup >= 0 and move["kind"] == "carry" and hasattr(self, "_positions"):
                    # In phase 4 (carry), height is _TRANSFER_HEIGHT regardless of support_z, so
                    # redirecting via slots + support=-1 pushes stacked bowls without touching _positions().
                    origin = getattr(getattr(env, "scene", None), "env_origins", None)
                    sup_xy = self._positions()[0, sup, :2] - (origin[0, :2] if origin is not None else 0.0)
                    self.support = keep[3].clone()
                    self.support[0, k] = -1
                    self.slots[0, k] = sup_xy + shift
                else:
                    self.slots[0, k] += shift
            else:
                self._grasp_offset_xy = keep[0] + shift
                self._pick_yaw = keep[1] + move["yaw"]
                # Hold height until the teacher is aligned with the true target again.
                self._approach_aligned[0] = False
            try:
                action = super().get_action(env)
            finally:
                self._grasp_offset_xy, self._pick_yaw, self.slots, self.support = keep
            if move["kind"] not in ("carry", "lower"):
                self._approach_aligned[0] = False
            self._advance_phase[0] = False
            self.settled[0] = 0
            return action

        def save_deviations(self):
            if self._active is not None:
                self._finish()
            if self._resting is not None:
                self.deviations.append(dict(self._resting, end=int(self.env.tick)))
                self._resting = None
            with (out / "deviation.json").open("x") as f:
                json.dump(dict(version=1, seed=int(seed), rows=self.deviations), f, allow_nan=False, indent=1)

    expert.__class__ = Deviating
    expert.deviations, expert._active, expert._planned, expert._pending = [], None, -1, {}
    expert._resting, expert._rested = None, -1
    return expert


def valid_mask(rows, frames):
    """True where the recorded action is a correct demonstration."""
    keep = np.ones(frames, dtype=bool)
    for r in rows:
        if not 0 <= r["start"] < r["end"] <= frames or (r["kind"] != REST and r["end"] - r["start"] > MAX_TICKS + 1):
            raise ValueError(f"invalid deviation {r}")
        keep[r["start"] : r["end"]] = False
    return keep
