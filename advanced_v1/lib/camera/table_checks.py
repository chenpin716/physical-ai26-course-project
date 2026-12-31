"""Adv 45° demonstration guards. No object states or rendered labels."""

from collections import Counter
import numpy as np
from .adv45 import _slot_projection
from hybrid.vision import Reobserve
from hybrid.motion import STEP, clear

HOME = np.array([0, -np.pi / 4, 0, -3 * np.pi / 4, 0, np.pi / 2, np.pi / 4])
# Max joint radians/tick, minimum motion ticks, endpoint settling ticks.
TIMING = {
    "approach": (0.0145, 15, 9),
    "align": (0.010, 38, 13),
    "close": (0, 0, 18),
    "lift": (0.008, 44, 13),
    "carry": (0.009, 32, 12),
    "lower": (0.008, 45, 14),
    "release": (0, 0, 18),
    "retreat": (0.012, 34, 8),
    "home": (0.0145, 15, 20),
}


def retime(start, leg):
    """Sample by cumulative joint distance with smooth ramps at both ends."""
    speed, minimum, hold = TIMING[leg.name]
    path = np.vstack([start, leg.path])
    distance = np.r_[0, abs(np.diff(path, axis=0)).max(1).cumsum()]
    if not np.isfinite(path).all():
        raise ValueError("invalid path")
    tail = np.repeat(path[-1:], hold, axis=0)
    if distance[-1] < 1e-8:
        return tail
    if not speed:
        raise ValueError("motion during grip transition")
    ramp = 9
    n = max(minimum, 2 * ramp, int(np.ceil(distance[-1] / speed)) + ramp)
    i = np.arange(n) + 0.5
    v = np.minimum(1, np.minimum(i, n - i) / ramp)
    d = distance[-1] * v.cumsum() / v.sum()
    moving = np.column_stack([np.interp(d, distance, col) for col in path.T])
    return np.vstack([moving, tail])


def follow(start, samples, sense):
    """Subdivide a reference segment on measured lag. Never skip a waypoint."""
    last = np.asarray(start, float)
    for j, goal in enumerate(samples):
        for _ in range(6):
            q = np.asarray(sense(), float)
            if q.shape != (7,) or not np.isfinite([q, last, goal]).all():
                raise Reobserve("invalid tracking input")
            lag = last - q
            if max(abs(lag)) > STEP + 0.002 or max(abs(goal - last)) > STEP:
                raise Reobserve("tracking discontinuity")
            error = goal - q
            peak = float(max(abs(error)))
            if peak <= STEP:
                last = goal
                yield j, last, None
                break
            # Keep the nominal path direction for all joints. Only advance as
            # far as the first joint reaching the inner limit allows.
            delta = goal - last
            bound = np.sign(error) * STEP
            over = abs(error) > STEP
            if np.any(over & (error * delta <= 0)):
                raise Reobserve("tracking outside recoverable segment")
            alpha = float(np.min((bound[over] - lag[over]) / delta[over]))
            if alpha < -1e-6:
                raise Reobserve("tracking drift")
            last = last + max(0.0, alpha) * delta
            yield j, last, peak
        else:
            raise Reobserve("tracking stalled")


# The number of post-action hold frames is part of the diagnostic horizon.
MAX_EXTRA_HOLD = 45


def settled(name, goal, recent):
    """Require three consecutive small joint errors and small measured motions."""
    q = np.asarray(recent, float)
    if q.shape != (4, 7) or not np.isfinite(q).all():
        raise Reobserve("invalid settling feedback")
    error = float(abs(q[1:] - goal).max())
    speed = float(abs(np.diff(q, axis=0)).max())
    # Use tighter tolerances at the rim and at the stationary scan pose.
    tolerance = {"align": 0.005, "home": 0.008}.get(name, 0.015)
    velocity = 0.0015 if name in ("align", "lower", "home") else 0.0025
    return error <= tolerance and speed <= velocity


def bowl_handoff(goal, recent, lift, samples, boxes):
    """Match a stable rim pinch to the start of the checked loaded ascent."""
    state = np.asarray(recent, float)
    if state.shape != (4, 9) or not np.isfinite(state).all():
        raise Reobserve("invalid pinch feedback")
    if lift.name != "lift" or lift.load is None or lift.load.cup or lift.grip != -1:
        raise Reobserve("expected loaded bowl ascent")
    q = state[:, :7]
    widths = state[:, 7:].sum(1)
    # A steady pinch can deflect the arm away from its unloaded target. Only
    # accept if the same four poses fit a single, nearby ascending waypoint.
    if (
        widths.min() < 0.004
        or widths.max() > 0.011
        or np.ptp(widths) > 0.0003
        or abs(np.diff(q, axis=0)).max() > 0.0006
        or abs(q - goal).max() > STEP
        or settled("close", goal, q)
    ):
        return None
    candidates = samples[:8]
    distance = abs(candidates - goal).max(1)
    residual = abs(candidates[:, None] - q).max((1, 2))
    eligible = np.flatnonzero((distance <= 0.015) & (residual <= 0.010))
    if not len(eligible):
        return None
    k = int(eligible[residual[eligible].argmin()])
    if not clear(np.vstack([q, candidates[k]]), boxes, lift.load):
        raise Reobserve("blocked loaded handoff")
    return dict(
        index=k,
        reference_gap=float(distance[k]),
        error=float(residual[k]),
        original_error=float(abs(q - goal).max()),
        width=float(widths.mean()),
    )


def cup_handoff(goal, recent, lift, samples, boxes):
    """Leave table contact only with a settled pinch and a clear upward entry."""
    from hybrid.motion import fk

    state = np.asarray(recent, float)
    if state.shape != (4, 9) or not np.isfinite(state).all():
        raise Reobserve("invalid cup feedback")
    if lift.name != "lift" or lift.load is None or not lift.load.cup or lift.grip != -1:
        raise Reobserve("expected cup ascent")
    q = state[:, :7]
    widths = state[:, 7:].sum(1)
    if (
        widths.min() < 0.004
        or widths.max() > 0.011
        or np.ptp(widths) > 0.0003
        or not settled("close", goal, q)
    ):
        return None
    # A supported cup may still be moving down when the jaws stop closing.
    # Veto that handoff before the first lift command. These extrapolated
    # poses are only a check, never targets sent to the robot.
    velocity = (q[-1] - q[-3]) / 2
    drift = q[-1] + np.arange(4)[:, None] * velocity
    if not clear(drift, boxes, lift.load):
        return None
    candidates = samples[:8]
    nodes, r, _ = fk(np.vstack([q[-1], candidates]))
    lip = nodes[:, -1] + 0.081 * r[:, :, 2] + lift.load.side * 0.033 * r[:, :, 1]
    rise = lip[1:, 2] - lip[0, 2]
    residual = abs(candidates - q[-1]).max(1)
    valid = (
        (rise >= 0.0003)
        & (abs(candidates - goal).max(1) <= 0.015)
        & (residual <= 0.012)
    )
    for k in np.flatnonzero(valid):
        if clear(np.vstack([q[-1], candidates[k]]), boxes, lift.load):
            return dict(
                index=int(k),
                rise=float(rise[k]),
                error=float(residual[k]),
                width=float(widths.mean()),
            )
    return None


class ApproachDamping:
    """Bounded velocity feedback for the open-hand turn into alignment."""

    gain = np.array([2.0, 2.4, 1.7, 1.5, 0.3, 0.3, 0.3])

    def __init__(self, previous_q, previous_command, command):
        self.q = np.asarray(previous_q, float)
        self.command = self.reference = np.asarray(command, float)
        self.delta = self.command - previous_command
        self.correction = np.zeros(7)

    def apply(self, target, state):
        state = np.asarray(state, float)
        if (
            np.shape(state) != (7,)
            or not np.isfinite([target, state, self.q, self.delta, self.command]).all()
            or abs(self.command - state).max() > STEP + 0.002
            or abs(target - self.reference).max() > STEP
        ):
            raise Reobserve("invalid turn feedback")
        mismatch = self.delta - (state - self.q)
        self.delta = target - self.reference
        self.q, self.reference = state, target
        correction = np.clip(self.gain * mismatch, -0.008, 0.008)
        self.correction += np.clip(
            0.5 * (correction - self.correction), -0.0015, 0.0015
        )
        lo = np.maximum(state, self.command) - STEP
        hi = np.minimum(state, self.command) + STEP
        self.command = np.clip(target + self.correction, lo, hi)
        return self.command


def execute_leg(
    name, start, samples, sense, *, contact=None, through=False, require_contact=False
):
    """Preserve nominal dwell. Hold the same endpoint only while still moving."""
    if require_contact and (name != "close" or contact is None):
        raise ValueError("missing contact check")
    if through and name not in ("approach", "lift", "carry"):
        raise ValueError("mandatory contact or scan dwell")
    recent = []
    for j, target, peak in follow(start, samples, sense):
        yield j, target, peak
        if j >= len(samples) - 4:
            recent.append(np.array(sense(), copy=True))
    for extra in range(MAX_EXTRA_HOLD + 1):
        if through and np.max(abs(recent[-1] - samples[-1])) <= 0.015:
            return
        if (
            not through
            and not require_contact
            and settled(name, samples[-1], recent[-4:])
        ):
            return
        if name == "close" and contact is not None and contact():
            return
        if extra == MAX_EXTRA_HOLD:
            break
        yield len(samples) + extra, samples[-1], None
        recent.append(np.array(sense(), copy=True))
    raise Reobserve("not settled " + name)


def inventory(targets):
    counts = Counter()
    for t in targets:
        counts[t.color] += int(t.est_level) + 1
    return counts


def verify_removal(before, after, uid):
    expected = inventory(before)
    source = next(t for t in before if t.uid == uid)
    expected[source.color] -= 1
    if inventory(after) != expected:
        raise Reobserve("source count mismatch")
    for t in before:
        level = t.est_level - int(t.uid == uid)
        if level < 0:
            continue
        nearby = [
            u
            for u in after
            if u.color == t.color
            and u.est_level == level
            and np.hypot(u.est_x - t.est_x, u.est_y - t.est_y) < 0.024
        ]
        if len(nearby) != 1:
            raise Reobserve("source column moved or misidentified")


def slot_evidence(before, previous, current, cue):
    """Check the projected rim after withdrawal, against two settled frames."""
    color = cue.slot.split("/")[1]
    x, y = map(round, _slot_projection(color, cue.slot, cue.level))
    dx, dy = (13, 10) if color in ("orange", "white") else (21, 14)
    roi = np.s_[y - dy : y + dy, x - dx : x + dx]
    a, b, c = (im[roi].astype(np.int16) for im in (before, previous, current))
    r, g, blue = c.transpose(2, 0, 1)
    match = {
        "black": (r < 94) & (g < 85) & (blue < 82),
        "gray": (r > 79)
        & (r < 225)
        & (abs(r - g) < 46)
        & (abs(g - blue) < 47)
        & (g < r + 14),
        "white": (r > 155) & (g > 142) & (blue > 120) & (abs(r - g) < 42),
        "orange": (r > 120) & (r > g + 45) & (g > blue + 26),
    }[color]
    changed = abs(a - c).max(2) > 24
    motion = float(abs(b - c).mean())
    fraction = float(match.mean())
    change = float((match & changed).mean())
    return dict(
        color_fraction=fraction,
        changed_color=change,
        mean_delta=motion,
        stable=motion < 6
        and fraction > 0.35
        and change > (0.08 if cue.level else 0.25),
    )


class SourceMasks:
    """Separate only proposals inside known destination regions. Keep raw SAM."""

    def __init__(self, recorder):
        self.recorder = recorder
        self.slots = {}
        self.tile = 0
        self.excluded = []

    def infer(self, rgb, prompts, threshold):
        from .bowl_tiles import WINDOWS

        if rgb.shape[:2] == (480, 640):
            self.tile = 0
            x = y = 0
        else:
            x, y, _, _ = WINDOWS[self.tile]
            self.tile += 1
        for c, s, m in self.recorder.infer(rgb, prompts, threshold):
            if (
                not self.slots
                or not m.any()
                or m.shape != rgb.shape[:2]
                or m.dtype != bool
            ):
                yield c, s, m
                continue
            ys, xs = np.nonzero(m)
            u, v = float(np.median(xs) + x), float(np.median(ys) + y)
            if y + ys.max() < 276 and any(
                (c == color or (c == "bowl" and color in ("black", "gray")))
                and abs(u - px) < 34
                and abs(v - py) < 52
                for color, slots in self.slots.items()
                for j, slot in enumerate(slots)
                for px, py in [
                    _slot_projection(
                        color, slot, j if color in ("black", "gray") else 0
                    )
                ]
            ):
                self.excluded.append((c, u, v))
                continue
            yield c, s, m
