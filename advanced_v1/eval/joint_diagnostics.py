"""Passive policy diagnostics. Only camera observations, estimates and robot state enter here."""
from collections import deque

import cv2
import numpy as np


def values(vector):
    return [float(v) if np.isfinite(v) else None for v in vector]


def describe_target(t):
    return dict(uid=str(t.uid), color=t.color, xy=[float(t.est_x), float(t.est_y)],
                source_level=int(t.est_level))


def gripper_gate(want, previous, picking, allowed, ready, released):
    if want == previous:
        return "hold"
    if (want < 0) != picking:
        return "wrong_task"
    if released:
        return "already_released"
    if want < 0 and not allowed:
        return "close_geometry"
    if want > 0 and not ready:
        return "lift_not_ready"
    return "close" if want < 0 else "open"


class JointTrace:
    """Retain lossless keyframes, not videos. Never request an extra model render."""
    def __init__(self, path):
        self.path = path / "observations"
        self.path.mkdir()
        self.history = deque(maxlen=4)
        self.last = None

    def save(self, name, *images):
        p = self.path / (name + ".png")
        rgb = np.hstack(images) if len(images) > 1 else images[0]
        if not cv2.imwrite(str(p), rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(str(p))

    def begin(self, n, row, q, front, wrist, targets, item, retries, deferred, decision):
        self.prefix = f"{n:02d}-"
        self.history.clear()
        self.last = None
        self.saved = set()
        self.row = row
        row["diagnostics"] = self.meta = dict(
            q_start=values(q), target=describe_target(item), scene=list(map(describe_target, targets)),
            destination_level=int(row["level"]), preceding_retries=int(retries),
            deferred_xy=[values(p) for p in deferred], blocked_pairs=len(decision.get("blocked", ())),
            frames={}, policy_ticks=0,
        )
        self.save(self.prefix+"start", front, wrist)

    def inference(self, tick, front, wrist, picking, near):
        self.last = (tick, front, wrist)
        self.mask(("near" if near else "approach") if picking else ("lower" if near else "carry"))

    def mask(self, label):
        if self.last is None or label in self.saved:
            return
        self.saved.add(label)
        t, front, wrist = self.last
        self.meta["frames"][label] = int(t)
        self.save(self.prefix+label, front, wrist)

    def action(self, prop, previous, picking, allowed, ready, released, idx, horizon, guide):
        want = 1 if float(prop[7]) >= 0 else -1
        gate = gripper_gate(want, previous, picking, allowed, ready, released)
        self.tick = dict(raw=values(prop), gate=gate, close_allowed=bool(allowed),
                         grip_before=int(previous), chunk_index=int(idx), horizon=int(horizon),
                         mask_tick=int(self.last[0]), point=values(np.ravel(guide.point)) if guide.point is not None else None)
        if gate not in ("hold", "close", "open"):
            self.mask("blocked")

    def observed(self, q, a, nxt, front, wrist, xy, z, center, first_lift):
        self.meta["policy_ticks"] += 1
        self.tick.update(q=values(q), sent=values(a), next_q=values(nxt),
                         xy_mm=round(xy, 3), dz_mm=round(z, 3), center_mm=round(center, 3))
        if self.tick["gate"] in ("close", "open"):
            self.save(self.prefix+self.tick["gate"], front, wrist)
        if first_lift:
            self.save(self.prefix+"lift", front, wrist)

    def end(self, name, tick, q, front, wrist, reason=None):
        self.meta.update(end=name, end_tick=int(tick), q_end=values(q), reason=reason)
        self.mask("last_input")
        self.save(self.prefix+"end", front, wrist)
        if name == "withdrawn" and len(self.history) == self.history.maxlen:
            self.save(self.prefix+"previous", self.history[0])
