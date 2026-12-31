"""What is still on the table, kept across scans. Front RGB and past scans only.

Each scan used to start from nothing: one missed object vanished from the planner's
graph, one misread stack ended the table, and an empty scan meant "finished".
The memory knows every column and its height, so it knows what the next scan must show:

- a bowl taken off a stack leaves the same column one level lower. The scan often misses that
  newly bared bowl or reads the bottom one instead, so the memory looks for it at its known place;
- any other column stays as it was while its own pixels are unchanged;
- `remaining` says how many objects are left, so an empty scan alone is not the end.

The memory only speaks up when the scan's count disagrees with `remaining`, and only
when its correction brings the two closer.
"""
from copy import copy

import cv2
import numpy as np

import tilt_rim
from camera.adv45 import L, VIEW
from hybrid.vision import Reobserve, dispatch
from refine.scan import rect

SAME_M = 0.05  # columns are at least 6 cm apart
SAME_RGB = 26  # per-channel change still seen as the same surface, as in the mask tracker
KEPT = 0.85  # share of the mask that must be unchanged


def bowls(rows):
    return sum(int(t.est_level) + 1 for t in rows if t.kind == "bowl")


def count(rows):
    return bowls(rows) + sum(t.kind == "cup" for t in rows)


def _near(t, rows):
    return next((r for r in rows if np.hypot(r.est_x - t.est_x, r.est_y - t.est_y) < SAME_M), None)


def unchanged(t, before, now):
    a = before[t.mask].astype(np.int16)
    return len(a) > 0 and float((abs(a - now[t.mask]).max(1) < SAME_RGB).mean()) >= KEPT


def stacked_bowl(rgb, old, level, masks):
    """The bowl at a known column and height, from the SAM mask whose outline fits it best."""
    z = L.TABLE_Z + 0.054 + level * L.BOWL_STACK_STEP
    steps = np.arange(-0.012, 0.0121, 0.004)
    grid = np.array([(old.est_x + a, old.est_y + b, z) for a in steps for b in steps])
    best = None
    for colour, score, m in masks:
        if colour not in ("black", "gray", "bowl") or m.sum() < 400:
            continue
        x, y, w, h = rect(m)
        u, v = VIEW.project(grid[len(grid) // 2][None])[0]
        if not (x - 8 <= u <= x + w + 8 and y - 8 <= v <= y + h + 8):
            continue
        s = tilt_rim._Scorer(rgb, m).shape(grid, np.eye(3))
        j = int(s.argmax())
        if s[j] >= tilt_rim.UPRIGHT_SHAPE and (best is None or s[j] > best[0]):
            best = float(s[j]), colour, m, grid[j]
    if best is None:
        return None
    _, colour, m, xyz = best
    if colour == "bowl":  # SAM saw a bowl but named no colour: black ones stay below 80, grey ones above 115
        tone = float(np.median(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[m]))
        if 85 <= tone <= 105:
            return None
        colour = "black" if tone < 85 else "gray"
    t = copy(old)
    if hasattr(t, "lean"):
        del t.lean
    t.color, t.mask, t.est_level, t.est_height = colour, m.copy(), level, 0.054 + level * L.BOWL_STACK_STEP
    t.est_x, t.est_y = map(float, xyz[:2])
    t.u, t.v = VIEW.project(xyz[None])[0]
    return t


class TableMemory:
    def __init__(self):
        self.total = None  # objects on the table at the start
        self.rows = []  # last accepted view
        self.rgb = None
        self.filled = 0
        self.unseen = []  # columns that should be there but were not found, never given to the planner
        self.log = dict(bared=0, kept=0, relevelled=0, looked_again=0)

    def remaining(self, slots):
        return 0 if self.total is None else max(0, self.total - sum(map(len, slots.values())))

    def fill(self, rgb, targets, tick, slots, picked=None, proposals=None):
        """Complete one scan. `targets` may be empty when the scan failed.

        `picked` is the target just taken off the table; `proposals()` gives SAM masks (colour, score, mask).
        """
        rows, self.filled, self.unseen = list(targets), 0, []
        if self.rgb is None:
            return rows
        left, masks = self.remaining(slots), None
        for old in self.rows:
            if count(rows) == left:
                break
            level, taken = int(old.est_level), picked is not None and _near(picked, [old]) is not None
            if taken:
                if level == 0:
                    continue
                level -= 1
            now = _near(old, rows)
            if now is not None and now.est_level == level:
                continue
            if not taken and unchanged(old, self.rgb, rgb):
                t = copy(old)
            elif old.kind == "bowl" and proposals is not None:
                masks = proposals() if masks is None else masks
                t = stacked_bowl(rgb, old, level, masks)
            else:
                t = None
            if t is None:
                if now is None:
                    # Not found this time. Keep looking for it at this height in later scans.
                    t = copy(old)
                    t.est_level, t.est_height = level, old.est_height - (int(old.est_level) - level) * L.BOWL_STACK_STEP
                    t.mask = np.zeros_like(old.mask)
                    self.unseen.append(t)
                continue
            t.tick = tick
            t.uid = t.track_id = f"mem{tick}_{self.filled}"
            trial = [r for r in rows if r is not now] + [t]
            if abs(count(trial) - left) >= abs(count(rows) - left):
                continue
            try:
                dispatch(trial, slots, defer_order=True)
            except Reobserve:
                continue
            rows = trial
            self.filled += 1
            self.log["bared" if taken else "kept" if now is None else "relevelled"] += 1
        return rows

    def accept(self, rgb, rows, slots):
        if self.total is None:
            self.total = count(rows)
        # A stack can hide behind another object at first. Never forget an object seen later.
        self.total = max(self.total, min(16, count(rows) + sum(map(len, slots.values()))))
        self.rows, self.rgb = list(rows), rgb.copy()
        if count(rows) < self.remaining(slots):
            self.rows += [t for t in self.unseen if _near(t, rows) is None]
        self.unseen = []
