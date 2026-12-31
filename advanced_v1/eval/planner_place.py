"""Planner carries and places what Pi0.5 picked. One path per object, computed once after the lift.

Inputs are RGB targets from the scan, reserved slots and arm state. No simulator poses, and no
image correction on the way. `PlannerPlace` only overrides `act` after a confirmed lift; picking,
prompts, masks, retries and the episode loop stay in `eval_adv45_joint.py`, which is unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from camera.adv45 import check_arm
from camera.compact import carry_obstacles
from color16.layout import SLOTS, L
from hybrid.control import vertical
from hybrid.motion import LIMITS, STEP, Blocked, Load, clear, envelope, fk, ik, route, scene_boxes
from hybrid.vision import Reobserve

TIP_M = 0.1034  # hand frame to fingertip, as in color16.adv45_dual_mask
LIP_M = {"cup": 0.033, "bowl": 0.057}  # object centre to pinched rim: hybrid.motion's own load model
PINCH_M = {"cup": 0.081, "bowl": 0.087}
RIM_M = {"cup": 0.097, "bowl": 0.054}  # rim above the surface it stands on
# A pinched rim aligns with the pads, so the object leans in the hand. The demonstrations level it
# with a constant wrist tilt (medians over 1,128 cups and 1,336 bowls).
TILT_RAD = {"cup": np.radians(3.8), "bowl": np.radians(11.2)}
CLEARANCE_M = {"cup": 0.001, "bowl": 0.004}
HOVER_M = 0.135
TURNS = [0] + [s * t for t in range(10, 181, 10) for s in (1, -1)]
OPEN_TICKS = 8
MIN_SETTLE, MAX_SETTLE, STILL_RAD = 5, 24, 0.0015  # open once the arm has stopped, not at a fixed tick
SPEED = 0.034  # rad per tick
# One-step joint response to position commands: dq = (u-q)A + (u_prev-q)B + dq_prev C. Fitted on
# demonstration joints and commands (no object data), checked on evaluator logs: `joint_response.json`.
_R = json.loads(Path(__file__).with_name("joint_response.json").read_text())
A, B, C = (np.array(_R[k]) for k in "ABC")
A_INV = np.linalg.inv(A)
TRACK_GAIN = 0.2  # share of the joint error removed per tick
MAX_LEAD = 0.2  # rad, inside the evaluator's 0.24


def tip(q, along=TIP_M):
    nodes, rot, _ = fk(np.asarray(q, float)[:7])
    return nodes[0, -1] + along * rot[0, :, 2], rot[0]


def heading(rot):
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


def upright(yaw, tilt=0.0):
    """Hand pointing down at `yaw`, then turned by `tilt` about its own x axis."""
    c, s, ct, st = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
    return np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]]) @ np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])


def reach(q, point, rot):
    """Damped IK for a full hand orientation, same limits and tolerances as `hybrid.motion.ik`."""
    import cv2

    q, lim = np.array(q, float), LIMITS + [STEP + 0.002, -STEP - 0.002]
    q = np.clip(q, *lim.T)
    for _ in range(60):
        nodes, r, axes = fk(q)
        now = nodes[0, -1] + TIP_M * r[0, :, 2]
        dr, dp = cv2.Rodrigues(rot @ r[0].T)[0].ravel(), point - now
        if np.linalg.norm(dp) < 5e-4 and np.linalg.norm(dr) < 0.005:
            return q
        j = np.column_stack((np.cross(axes[0], now - nodes[0, 1:8]), 0.25 * axes[0])).T
        delta = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), np.r_[dp, 0.25 * dr])
        for _ in range(7):
            stuck = ((q <= lim[:, 0] + 1e-8) & (delta < 0)) | ((q >= lim[:, 1] - 1e-8) & (delta > 0))
            if not stuck.any():
                break
            j[:, stuck] = 0
            delta = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), np.r_[dp, 0.25 * dr])
        q = np.clip(q + delta / max(1, abs(delta).max() / 0.2), *lim.T)
    raise Blocked("unreachable tilted pose")


def levelled(path, weight, side, kind):
    """Tilt the hand along a level path without moving the object it holds."""
    out, q = [], path[0]
    for u, w in zip(path, weight):
        t, r = tip(u)
        yaw, angle = heading(r), -side * w * TILT_RAD[kind]
        centre = t[:2] + side * LIP_M[kind] * upright(yaw)[:2, 1]
        rot = upright(yaw, angle)
        goal = np.r_[centre - side * LIP_M[kind] * rot[:2, 1], t[2]]
        q = reach(u if not out else out[-1] + (u - prev), goal, rot)
        out.append(q)
        prev = u
    return np.array(out)


def retime(path, speed=SPEED, start=10, end=24):
    """One smooth sweep through `path`: no stops at the waypoints, slow near the end."""
    path = np.asarray(path, float)
    s = np.r_[0, np.cumsum(np.abs(np.diff(path, axis=0)).max(1))]
    keep = np.r_[True, np.diff(s) > 1e-9]
    path, s = path[keep], s[keep]
    n = start + end
    while True:
        k = np.arange(1, n + 1)
        # raised-cosine ramps: speed and acceleration start and finish at zero
        ramp = (1 - np.cos(np.pi * np.clip(k / start, 0, 1))) / 2 * (1 - np.cos(np.pi * np.clip((n + 1 - k) / end, 0, 1))) / 2
        v = ramp * s[-1] / ramp.sum()
        if v.max() <= speed:
            break
        n += 2
    want = np.r_[0, np.cumsum(v)]
    out = np.column_stack([np.interp(want, s, path[:, j]) for j in range(7)])
    kernel = np.hanning(9)[1:-1]
    kernel /= kernel.sum()
    pad = np.vstack([np.repeat(out[:1], 3, 0), out, np.repeat(out[-1:], 3, 0)])
    return np.column_stack([np.convolve(pad[:, j], kernel, "valid") for j in range(7)])


class Follower:
    """Tracks one fixed joint path. Reads joint angles only; the path itself never changes."""

    def __init__(self, want, q, dq):
        want, q, dq = np.asarray(want, float), np.asarray(q, float), np.asarray(dq, float)
        k = np.arange(len(want))[:, None]
        # Let the present velocity die out over a few ticks instead of cancelling it at once.
        glide = (0.75 - 0.75 ** (k + 1)) / 0.25 * dq * np.clip(1 - k / 20, 0, 1) ** 2
        self.want = want + (q - want[0]) * np.clip(1 - k / 15, 0, 1) + glide

    def __len__(self):
        return len(self.want) - 1

    def command(self, k, q, dq, u_prev):
        """Past the end of the path it keeps holding the last pose."""
        end = len(self)
        goal = self.want[min(k + 1, end)] + (1 - TRACK_GAIN) * (q - self.want[min(k, end)])
        u = q + (goal - q - (u_prev - q) @ B - dq @ C) @ A_INV
        return np.clip(u, q - MAX_LEAD, q + MAX_LEAD)


def payload_clear(path, side, kind, boxes):
    """The carried object against the scene, on the level twin of the tilted path."""
    if kind == "cup":
        load = Load(True, side, L.CUP_HALF[0], heading(tip(path[0])[1]), compact=True)
    else:
        load = Load(False, side, compact=True, tapered=True)
    return clear(path, boxes, load)


def plan_place(q, grasp_q, item, slot, level, targets, slots):
    """Path from the lifted pose to the slot and straight back up. Raises Blocked if none is clear."""
    kind = item.kind
    q = np.asarray(q, float)[:7]
    held_tip, rot = tip(grasp_q)
    # Which finger side holds the object is the only thing taken from the RGB position.
    side = 1 if (np.array([item.est_x, item.est_y]) - held_tip[:2]) @ rot[:2, 1] > 0 else -1
    rise = L.BASKET_FLOOR_Z - L.TABLE_Z + (level - item.est_level) * L.BOWL_STACK_STEP
    low_z = held_tip[2] + rise + CLEARANCE_M[kind]
    # hybrid.motion's load hangs at a fixed pinch depth. Check the object where it really hangs.
    depth = held_tip[2] - L.TABLE_Z - RIM_M[kind] - item.est_level * L.BOWL_STACK_STEP
    hang = np.array([0, 0, PINCH_M[kind] - TIP_M - depth])
    boxes = tuple(scene_boxes(targets, slots, item.uid, slot, compact=True))
    start, r0 = tip(q)
    yaw0 = heading(r0)
    # Lower bowls of the source stack stay behind.
    left = carry_obstacles(tuple(scene_boxes(targets, slots, compact=True)), item)
    top_z = max(low_z + HOVER_M, start[2] + 0.02)
    reasons = []
    for raise_m in (0.0, 0.004, 0.008) if kind == "cup" or level else (0.0, 0.009, 0.0135):
        for turn in TURNS:
            yaw = yaw0 + np.radians(turn)
            xy = np.array(SLOTS[slot]) - side * LIP_M[kind] * upright(yaw)[:2, 1]
            low, high = np.r_[xy, low_z + raise_m], np.r_[xy, top_z]
            try:
                up = vertical(q, start, np.r_[start[:2], top_z], yaw0, TIP_M, reserve=True)
                over = ik(up[-1], high, yaw, TIP_M, reserve=True)
                down = vertical(over, high, low, yaw, TIP_M, reserve=True)
                twin = vertical(ik(over, high + hang, yaw, TIP_M, reserve=True), high + hang, low + hang, yaw, TIP_M, reserve=True)
                if not payload_clear(twin, side, kind, boxes):
                    raise Blocked("lower")
                load = Load(kind == "cup", side, compact=True, tapered=kind == "bowl")
                across = route(up[-1], over, boxes, load)
                flat = np.vstack([up, across[1:], down])
                weight = np.r_[np.zeros(len(up)), np.linspace(0, 1, len(across) - 1), np.ones(len(down))]
                path = np.vstack([q, levelled(flat, weight, side, kind)])
                hand_boxes = [b for b in boxes if b.tag != "green"] if kind == "bowl" else boxes
                if not clear(path[1 + len(up):], hand_boxes, None):
                    raise Blocked("hand")
                if not clear(path[: 1 + len(up)], [b for b in left if b.tag != item.uid], None):
                    reasons.append("tight lift")  # Pi0.5 already started this lift; note it and go on
                back = np.vstack([path[-1], levelled(down[::-1], np.ones(len(down)), side, kind)])
                return dict(path=path, back=back, turn=turn, side=side, raise_mm=1e3 * raise_m, low=low.tolist(),
                            notes=reasons[-1:] if reasons and reasons[-1] == "tight lift" else [])
            except Blocked as exc:
                reasons.append(str(exc))
    raise Blocked("no clear placement: " + ", ".join(sorted(set(reasons))))


def exit_height(back, pending):
    """First sample on the way up from which the next scan can start; the whole way if none."""
    boxes = scene_boxes([], pending, compact=True)
    for k in range(len(back)):
        try:
            check_arm(back[k])
        except Reobserve:
            continue
        if clear(back[k], boxes):
            return k
    return None


class PlannerPlace:
    """Mixin for JointActorAdv45. Everything before a confirmed lift is the parent's own code."""

    context = None  # latest result of the unchanged planner, set by the entry script
    clamp = None

    def begin(self, item, pick, placed):
        super().begin(item, pick, placed)
        self.item, self.route, self.gave_up = item, None, None
        self.closed_q, self.last_q, self.sent = [], None, None
        self.log = getattr(self, "log", [])

    def act(self, tick, front, wrist, q, *, released=False, diagnostic=None, **kw):
        q = np.asarray(q, float)
        dq = np.zeros(7) if self.last_q is None else q[:7] - self.last_q
        self.last_q = q[:7].copy()
        if self.grip < 0 and not self.prompt.ready:
            self.closed_q.append(q[:7].copy())
        if not self.prompt.ready or self.gave_up:
            guide, a = super().act(tick, front, wrist, q, released=released, diagnostic=diagnostic, **kw)
            self.sent = np.asarray(a[:7], float)
            return guide, a
        if self.route is None:
            try:
                self._prepare(q, dq, tick)
            except Blocked as exc:  # Pi0.5 places this one, as before
                self.gave_up = str(exc)
                self.log.append(dict(tick=int(tick), fallback=str(exc)))
                return super().act(tick, front, wrist, q, released=released, diagnostic=diagnostic, **kw)
            if diagnostic is not None:
                diagnostic.inference(tick, front, wrist, False, False)
            self.last_front_vis, self.last_wrist_vis = front, wrist
        # Same prompt bookkeeping as the parent, including its check that the grip has not slipped.
        guide, _ = self.prompt.step_causal(tick, front, q, self.grip)
        k = self.step
        self.step += 1
        waited = k - len(self.carry)
        if self.open_at is None and waited >= MIN_SETTLE and (abs(dq).max() < STILL_RAD or waited >= MAX_SETTLE):
            self.open_at = k
        if self.open_at is None or k < self.open_at + OPEN_TICKS:
            arm = self.carry.command(k, q[:7], dq, self.sent)
        else:
            j = k - self.open_at - OPEN_TICKS
            if j == 0:
                self.leave = Follower(self.back, q[:7], dq)
            arm = self.leave.command(j, q[:7], dq, self.sent)
        prop = np.r_[arm, 1.0 if self.open_at is not None else -1.0]
        if diagnostic is not None:
            diagnostic.action(prop, self.grip, False, True, self.prompt.ready, released, k, len(self.carry), guide)
        if k == self.open_at:
            self.record["release_q"] = q[:7].tolist()
            self.record["settle_ticks"] = waited
            self.record["release_want"] = self.goal.tolist()
        a = type(self).clamp(q, prop)
        self.sent = np.asarray(a[:7], float)
        self.grip = 1 if float(a[7]) >= 0 else -1
        return guide, a

    def _prepare(self, q, dq, tick):
        targets, slots, place = self.context
        rows = np.array(self.closed_q)
        z = np.array([tip(r)[0][2] for r in rows])
        grasp = rows[max(int(np.argmax(z > z[:20].min() + 0.004)) - 1, 0) if (z > z[:20].min() + 0.004).any() else -1]
        found = plan_place(q, grasp, self.item, place.slot, int(place.level), targets, slots)
        goal, back = found["path"][-1], found["back"]
        pending = {**slots, self.item.color: [*slots.get(self.item.color, []), place.slot]}
        out = exit_height(back, pending)
        self.carry, self.back = Follower(retime(found["path"]), q[:7], dq), retime(back, end=8)
        self.sent = q[:7] if self.sent is None else self.sent
        self.open_at, self.step, self.goal = None, 0, goal
        self.route = found
        self.record = dict(tick=int(tick), color=self.item.color, slot=place.slot, level=int(place.level), turn=found["turn"],
                           side=found["side"], raise_mm=found["raise_mm"], notes=found["notes"], carry_ticks=len(self.carry),
                           leave_ticks=len(self.back)-1, scan_ready=out is not None, low=found["low"], grasp_q=grasp.tolist(), start_q=q[:7].tolist())
        self.log.append(self.record)


def save(actor, path):
    (Path(path) / "planner.json").write_text(json.dumps(actor.log, indent=1))
    actor.log = []
