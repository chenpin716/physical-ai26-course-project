"""Refine the depth of a front RGB bowl detection using the unmodified wrist view."""
import numpy as np

from color16.layout import L


_DEPTHS = np.arange(-30, 31) * .002
_ANGLES = np.arange(64) * (2 * np.pi / 64)
_RINGS = np.array([.055, .065])[:, None, None] * np.stack((np.cos(_ANGLES), np.sin(_ANGLES)), axis=1)


def _rotation(quat):
    w, x, y, z = quat
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])


def _rim_offset(rgb, xyz, rotation, center, level):
    # Search along the front bearing. Sample both sides of the physical rim.
    slope = (center[0]-L.FRONT_POSITION[0]) / (center[1]-L.FRONT_POSITION[1])
    offsets = _DEPTHS[:, None] * np.array([slope, 1.])
    ring = np.empty((len(offsets), 2, 64, 3))
    ring[..., :2] = (center + offsets)[:, None, None, :] + _RINGS
    ring[..., 2] = L.TABLE_Z + .050 + .0325 * level  # settled stack
    cam = (ring-xyz) @ rotation
    # Wrist ROS axes are hand +Y, -X, +Z. Ignore the finger/housing band.
    scale = (640*24/38.11) / np.maximum(cam[..., 2], .06)
    u = 320 + scale * cam[..., 1]
    v = 240 - scale * (cam[..., 0]-.04)
    valid = ((u > 2) & (u < 637) & (v > 2) & (v < 345) & (cam[..., 2] > .06)).all(axis=1)
    if valid.sum(axis=1).max() < 24:
        return None
    gray = rgb[np.clip(np.rint(v).astype(int), 0, 479), np.clip(np.rint(u).astype(int), 0, 639)].mean(-1)
    delta = gray[:, 1] - gray[:, 0]
    votes = valid & (delta > 28) & (gray[:, 0] < 170)
    score = (votes * np.minimum(delta, 80)).sum(axis=1) / 80
    i = int(score.argmax())
    rival = score[np.abs(_DEPTHS-_DEPTHS[i]) > .01401].max()
    if i in (0, len(score)-1) or score[i] < 24 or score[i]-rival < 5:
        return None
    return offsets[i]


class RimRecovery:
    """Remember a brief loss of alignment only within one verified open approach."""

    def __init__(self):
        self.target = None
        self.aligned = -100
        self.last = -100
        self.strikes = 0

    def observe(self, target, step, error_mm):
        if target is not self.target:
            self.target = target
            self.aligned = -100
        if error_mm <= 18:
            self.aligned = step
        # Require contiguous servo measurements. A missing sample may be a close command.
        if error_mm > 35 and step - self.aligned <= 25:
            self.strikes = self.strikes + 1 if step == self.last + 1 else 1
        else:
            self.strikes = 0
        self.last = step

    def lost(self, target, step):
        return target is self.target and self.strikes >= 3 and step == self.last + 1


class RimGuard:
    """Detect an open approach missing both pinch sides, even without a servo lock."""

    def __init__(self):
        self.target = None
        self.last = -100
        self.strikes = 0
        self.cross_mm = None

    def observe(self, target, step, age, xyz, quat, opening, command, offset):
        if target is not self.target or step != self.last + 1:
            self.strikes = 0
        self.target, self.last = target, step
        self.cross_mm = None
        if (offset is not None and target.kind == "bowl" and target.est_level in (2, 3)
                and age >= 47 and opening >= .045 and command[7] > 0):
            height = xyz[2] - L.TABLE_Z - .137 - target.est_level * L.BOWL_STACK_STEP
            delta = np.asarray(xyz[:2]) - (target.est_x, target.est_y) - offset
            axis = _rotation(quat)[:2, 1]
            length = np.linalg.norm(axis)
            if .045 <= height <= .095 and np.linalg.norm(delta) <= .100 and length >= .94:
                # A large error perpendicular to the jaw line cannot be fixed by changing sides.
                cross = abs(axis[0] * delta[1] - axis[1] * delta[0]) / length
                self.cross_mm = float(cross * 1000)
        self.strikes = self.strikes + 1 if self.cross_mm is not None and self.cross_mm > 45 else 0

    def lost(self, target, step):
        return target is self.target and self.strikes >= 3 and step == self.last + 1


class WristRimDepth:
    """One estimate per open approach. Never change target identity, masks or DP inputs."""

    def __init__(self):
        self.target = None
        self.samples = []
        self.offset = None

    def observe(self, target, age, rgb, xyz, quat):
        if age == 0 or target is not self.target:
            self.target = target
            self.samples.clear()
            self.offset = None
        if (self.offset is not None or target.kind != "bowl" or target.est_level not in (2, 3)
                or not 8 <= age <= 40 or age % 2 or rgb is None or rgb.shape != (480, 640, 3)
                or rgb.dtype != np.uint8):
            return None
        offset = _rim_offset(rgb, xyz, _rotation(quat), (target.est_x, target.est_y), target.est_level)
        if offset is None:
            return None
        self.samples.append((age, offset))
        if len(self.samples) < 3 or age - self.samples[-3][0] > 8:
            return None
        window = np.array([p for _, p in self.samples[-3:]])
        if np.ptp(window[:, 1]) > .01201:
            return None
        delta = np.median(window, axis=0)
        self.offset = delta if abs(delta[1]) >= .012 else np.zeros(2)
        return dict(depth_shift_mm=round(float(delta[1])*1000, 2), accepted=bool(self.offset[1]), age=age)
