"""Joint-feedback safety supervisor for the Adv45 diagnostic FSM."""

from dataclasses import replace
from time import perf_counter
import numpy as np
from hybrid.motion import STEP, Blocked, blend, clear, fk, ik
from hybrid.vision import Reobserve
from .pace import CHAIN, segment
from .table_checks import ApproachDamping, execute_leg

# Approximate response used for short lookahead, never for contact confirmation.
RESPONSE = np.array([0.10, 0.075, 0.13, 0.14, 0.40, 0.47, 0.48])
TRANSIT = {"carry", "approach", "home"}


def forecast(q, velocity, targets):
    """Predict eight joint updates, saturating each reference at the tracking bound."""
    path = [q]
    v = velocity
    for ref in targets:
        lead = np.clip(ref - path[-1], -STEP, STEP)
        v = v + RESPONSE * (lead - 2.07 * v)
        path.append(path[-1] + v)
    return np.asarray(path)


def risk(q, v, target, future, boxes, load, name=""):
    refs = np.empty((8, 7))
    refs[0] = target
    n = min(len(future), 7)
    if n:
        refs[1 : 1 + n] = future[:n]
    refs[1 + n :] = refs[n]
    pred = forecast(q, v, refs)
    # Check the immediate command AND the forecast, sharing the current knot.
    if np.max(abs(np.diff(pred, axis=0))) > STEP:
        return True
    if not clear(np.vstack([target, pred]), boxes, load):
        return True
    # The uncoupled model can underestimate sideways inertia when turning
    # into an occupied basket. Project coasting against the other stacks.
    if name == "lower":
        occupied = [b for b in boxes if b.tag.startswith("placed")]
        if occupied:
            coast = np.array([q, q + 5 * v])
            if clear(coast, (), load) and not clear(coast, occupied, load):
                return True
    return False


def brake(q, v, last, boxes, load, tick=0):
    """Check bounded deceleration, including the lag from the previous command."""
    low = np.maximum(q, last) - STEP
    high = np.minimum(q, last) + STEP
    if np.any(low > high) or not clear(q, boxes, load):
        raise Reobserve("unsafe recovery state")
    scale = np.array([2.5, 3.0, 2.0, 1.5, 0.3, 0.3, 0.3])
    if tick and abs(last - q).max() < 1e-6:
        scale *= 0
    for gain in (scale, 0.5, 0.0):
        ref = np.clip(q - np.clip(gain * v, -0.014, 0.014), low, high)
        # Recompute the braking command each tick. No stale motion is issued.
        path = forecast(q, v, [ref, ref, q])
        if abs(np.diff(path, axis=0)).max() <= STEP and clear(
            np.vstack([ref, path]), boxes, load
        ):
            return ref
    raise Reobserve("no checked braking command")


def alternatives(q, remaining, leg, yaw, offset):
    """Retain near-contact waypoints. Transit may use a shorter spatial detour."""
    end = remaining[-1]
    yield "rejoin", np.vstack([blend(q, remaining[0]), remaining[1:]])
    if leg.name not in TRANSIT:
        return
    yield "direct", blend(q, end)
    mid = (q + end) / 2
    xyz, r, _ = fk(np.array([q, mid, end]))
    tip = xyz[:, -1] + offset * r[:, :, 2]
    vec = tip[2, :2] - tip[0, :2]
    side = np.array([-vec[1], vec[0]]) / max(np.linalg.norm(vec), 0.001)
    for name, dz, lateral in (
        ("up", 0.055, 0),
        ("left", 0.025, 0.085),
        ("right", 0.025, -0.085),
        ("high", 0.110, 0),
    ):
        point = (tip[0] + tip[2]) / 2
        point[:2] += lateral * side
        point[2] = max(point[2], tip[1, 2]) + dz
        try:
            knot = ik(mid, point, yaw, offset, reserve=True)
        except Blocked:
            continue
        # Quadratic through the bypass knot. Bound the velocity before retiming.
        delta = knot - mid
        n = max(2, int(np.ceil(np.max(abs(end - q) + 4 * abs(delta)) / (STEP / 2))))
        u = np.linspace(0, 1, n + 1)[:, None]
        yield name, q + u * (end - q) + 4 * u * (1 - u) * delta


def shortest(q, remaining, leg, boxes, yaw, offset):
    """Shortest certified tool path among the generated options, preserving endpoints."""
    from hybrid.control import joint_reserve

    choices = []
    for name, path in alternatives(q, remaining, leg, yaw, offset):
        if not joint_reserve(path):
            continue
        sampled = segment(q, replace(leg, path=path), outgoing=leg.name in CHAIN)
        run = np.vstack([q, sampled])
        if abs(np.diff(run, axis=0)).max() > STEP / 2 + 1e-7 or not np.allclose(
            sampled[-1], remaining[-1], atol=1e-7, rtol=0
        ):
            continue
        nodes, r, _ = fk(run)
        tip = nodes[:, -1] + offset * r[:, :, 2]
        distance = float(np.linalg.norm(np.diff(tip, axis=0), axis=1).sum())
        choices.append((distance, len(sampled), name, run))
    # Evaluate the shortest first. Never accept an unchecked interpolation.
    for distance, _, name, run in sorted(choices, key=lambda row: row[:3]):
        if leg.name == "carry":
            from .compact import carry_reserve

            padded = carry_reserve(boxes)
            if not clear(run[min(len(run) // 3, 12) :], padded, leg.load):
                continue
        if clear(run, boxes, leg.load):
            return name, run[1:], distance
    raise NoRoute("all online routes blocked " + leg.name)


class NoRoute(Reobserve):
    pass


def drive(leg, samples, boxes, steps, row, plan, contact, monitor, remaining_budget):
    """Consume live measurements after every yield. Rebuild the suffix after braking."""
    name = leg.name
    stats = row.setdefault("online", dict(events=[], checks=0, peak_ms=0.0))
    attempts = 0
    moving = name in TRANSIT or name in ("lift", "lower", "align", "retreat")
    while True:
        damping = None

        def sense():
            return np.asarray(steps[-1]["q"][:7])

        last = np.asarray(steps[-1]["action"][:7])
        commands = execute_leg(
            name,
            last,
            samples,
            sense,
            contact=contact,
            through=name in CHAIN,
            require_contact=name == "close" and plan.legs[3].load.cup,
        )
        idx = 0
        while True:
            try:
                j, target, peak = next(commands)
            except StopIteration:
                return
            except Reobserve as exc:
                if not moving or str(exc) not in (
                    "tracking outside recoverable segment",
                    "tracking stalled",
                    "tracking drift",
                ):
                    raise
                reason = str(exc)
                break
            idx = min(j, len(samples) - 1)
            if name == "align" or (name == "approach" and j >= len(samples) - 9):
                if damping is None:
                    damping = ApproachDamping(
                        steps[-2]["q"][:7],
                        steps[-2]["action"][:7],
                        steps[-1]["action"][:7],
                    )
                corrected = damping.apply(target, sense())
                row["turn_correction"] = max(
                    row["turn_correction"], float(abs(corrected - target).max())
                )
                target = corrected
            if moving:
                start = perf_counter()
                q = sense()
                v = q - steps[-2]["q"][:7]
                live = monitor(boxes)
                danger = risk(q, v, target, samples[idx + 1 :], live, leg.load, name)
                stats["checks"] += 1
                stats["peak_ms"] = max(
                    stats["peak_ms"], (perf_counter() - start) * 1000
                )
                if danger:
                    reason = "forecast"
                    break
            else:
                live = monitor(boxes)
            if j >= len(samples):
                row["extra_hold"][name] += 1
            yield j, target, peak, live
        commands.close()
        event = dict(phase=name, frame=len(steps), cause=reason, index=idx)
        stats["events"].append(event)
        # A second attempt is useful only after advancing on the replacement.
        if attempts >= 2 or (attempts and idx < 4):
            raise NoRoute("repeated online obstruction " + name)
        attempts += 1
        for tick in range(13):
            q = sense()
            v = q - steps[-2]["q"][:7]
            last = np.asarray(steps[-1]["action"][:7])
            live = monitor(boxes)
            if abs(v).max() <= 0.0015 and abs(last - q).max() <= 0.006:
                break
            target = brake(q, v, last, live, leg.load, tick)
            yield idx, target, None, live
        else:
            raise Reobserve("braking did not settle " + name)
        event["brake_ticks"] = tick
        start = perf_counter()
        kind, samples, distance = shortest(
            q, samples[idx:], leg, live, plan.yaw, plan.offset
        )
        event.update(
            route=kind,
            metres=distance,
            ticks=len(samples),
            ms=(perf_counter() - start) * 1000,
        )
        if len(samples) >= remaining_budget():
            raise Reobserve("insufficient time for online route")


class RimWatch:
    """Conservative RGB updates for visible neighbours between stationary SAM scans."""

    def __init__(self, front, targets, active, events):
        import cv2

        self.templates = {}
        self.extra = {}
        self.events = events
        self.frame = -1
        gray = cv2.cvtColor(front, cv2.COLOR_RGB2GRAY)
        for t in targets:
            if t.uid == active:
                continue
            x, y, w, h = cv2.boundingRect(t.mask.view(np.uint8))
            if w < 10 or h < 8 or min(x, y, 640 - x - w, 480 - y - h) < 16:
                continue
            patch = gray[y : y + h, x : x + w].copy()
            if patch.std() < 6:
                continue
            self.templates[t.uid] = (x, y, w, h, patch, t.est_height)

    def update(self, rgb, frame):
        import cv2
        from color16.layout import L
        from .adv45 import VIEW

        if frame == self.frame:
            return
        self.frame = frame
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        for uid, (x, y, w, h, patch, height) in self.templates.items():
            # Partial occlusion is never evidence that the obstacle is gone.
            roi = gray[y - 16 : y + h + 16, x - 16 : x + w + 16]
            corr = cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(corr)
            shift = np.array(loc) - 16
            if score < 0.93 or corr[16, 16] > score - 0.1 or np.linalg.norm(shift) < 3:
                continue
            center = np.array([x + w / 2, y + h / 2])
            a, b = VIEW.inverse([center, center + shift], L.TABLE_Z + height)
            size = float(np.linalg.norm(b[:2] - a[:2]))
            if size < 0.009:
                continue
            if size > self.extra.get(uid, 0):
                self.extra[uid] = size + 0.004
                self.events.append(
                    dict(frame=frame, uid=uid, extension=self.extra[uid])
                )

    def apply(self, boxes):
        if not self.extra:
            return boxes
        # Keep the full swept disk/box, including the original estimate.
        return tuple(
            replace(
                b,
                half=(
                    max(b.half[0], 0.072 if b.upright_cup else 0) + self.extra[b.tag],
                    max(b.half[1], 0.072 if b.upright_cup else 0) + self.extra[b.tag],
                    b.half[2],
                ),
                upright_cup=False,
            )
            if b.tag in self.extra
            else b
            for b in boxes
        )
