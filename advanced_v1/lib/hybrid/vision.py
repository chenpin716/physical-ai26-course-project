"""V1 RGB observations. The SAM process is always supplied by the caller."""

from dataclasses import dataclass
from time import monotonic
from types import SimpleNamespace
import cv2
import numpy as np
from .ordering import exposed_episode
from .columns import exclusive, columns
from camera import BASE, ADV45, optics, mouth
from color16.tracker import RGBTracker, Candidate, _Detection
from color16.closed_loop import (
    DetectedTarget,
    estimate_tabletop_targets,
)
from color16.controller import Cue, Episode, Item, KINDS, frame, cup_slot_columns
from color16.layout import BASKET_PROFILE, L, SLOTS
from color16.safety_control import build_pure_rgb_obstacles

SHAPE = (480, 640)
PROMPTS = tuple((c, f"{c} {kind}") for c, kind in KINDS.items())
COMMANDS = (
    "Pick the bowl.",
    "Place the bowl.",
    "Stack the bowl.",
    "Pick the cup.",
    "Place the cup.",
)
ANGLES = np.arange(24) * np.pi / 12
NORMAL = np.column_stack((-np.sin(ANGLES), np.cos(ANGLES)))
TANGENT = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


class Reobserve(ValueError):
    pass


@dataclass
class Viewed(DetectedTarget):
    tick: int = -1
    profile: str = BASE
    pickable: bool = True


class SparseTracker(RGBTracker):
    def update(self, candidates):
        self.origins = {}
        return super().update(candidates)

    def _record(self, uid, detection):
        self.origins[uid] = detection.candidate
        return super()._record(uid, detection)

    def _detect(self, candidate):
        m = candidate.mask
        if candidate.color not in KINDS or m.shape != self.shape or m.dtype != bool:
            raise Reobserve("invalid V1 detection")
        x, y, w, h = cv2.boundingRect(m.view(np.uint8))
        if not w:
            raise Reobserve("empty detection")
        stats = cv2.moments(m[y : y + h, x : x + w].view(np.uint8), binaryImage=True)
        n = int(stats["m00"])
        return _Detection(
            candidate,
            x + stats["m10"] / n,
            y + stats["m01"] / n,
            n,
            (x, y, x + w, y + h),
        )


class Perception:
    """Fuse current-frame visual rims with one-to-one SAM support, never cached pixels."""

    def __init__(self, worker, detector, budget_s, clock=monotonic, *, profile=BASE):
        self.profile = profile
        self.camera = optics(profile)
        if not 0 < budget_s < float("inf"):
            raise ValueError("set measured latency budget")
        self.worker, self.detector, self.clock, self.budget = (
            worker,
            detector,
            clock,
            budget_s,
        )
        self.tracker = SparseTracker(SHAPE)
        self.last = -1
        self.instances = None

    def scan_table(self, rgb, q, tick, placed, current_tick):
        """New stationary Adv reservation only. Never refine an in-flight grasp."""
        self.instances = None
        if self.profile != ADV45:
            raise Reobserve("table refinement requires Adv 45")
        if np.shape(q) != (7,) or not np.isfinite(q).all():
            raise Reobserve("invalid arm joints")
        self.camera.check_arm(q)
        return self.scan(rgb, tick, placed, current_tick, _refine=True)

    def scan(
        self,
        rgb,
        tick,
        placed,
        current_tick,
        threshold=0.55,
        *,
        carried_uid=None,
        _refine=False,
    ):
        self.instances = None
        if (
            rgb.shape != (*SHAPE, 3)
            or rgb.dtype != np.uint8
            or tick <= self.last
            or tick != current_tick()
        ):
            raise Reobserve("out of order RGB")
        if tick - self.last > 1:
            for _ in range(min(3, tick - self.last - 1)):
                self.tracker.update([])
        self.last = tick
        start = self.clock()
        source = np.array(rgb, order="C", copy=True)
        rims = list(self.detector.candidates(source)) if self.profile == BASE else []
        matches = list(self.worker.infer(source, PROMPTS, threshold))
        for color, score, m in matches:
            if (
                color not in KINDS
                or not threshold <= score <= 1
                or m.shape != SHAPE
                or m.dtype != bool
                or not m.any()
            ):
                raise Reobserve("bad worker response")
        if self.profile == ADV45:
            matches = self.camera.bowl_consensus(source, matches)

        def guard():
            if (
                self.clock() - start > self.budget
                or tick != current_tick()
                or not np.array_equal(rgb, source)
            ):
                self.tracker.update([])
                raise Reobserve("expired SAM frame")

        guard()
        obstacle_only = set()
        if _refine:
            from camera.bowl_tiles import infer
            from camera.refine import merge

            if self.profile != ADV45 or carried_uid is not None:
                raise Reobserve("invalid table refinement")
            # Probe on a throwaway tracker. Only the final same-tick candidates
            # may advance the persistent tracker.
            local = Perception(
                SimpleNamespace(infer=lambda *args: matches),
                None,
                self.budget,
                self.clock,
                profile=self.profile,
            )
            try:
                tops = local.scan(source, tick, placed, current_tick)
                retry = any(not t.pickable for t in tops)
            except Reobserve as exc:
                if str(exc) not in (
                    "unexplained RGB outline on table",
                    "ambiguous mask interiors",
                    "inconsistent bowl layers",
                    "arc and base disagree",
                ):
                    raise
                retry = True
            if retry:
                tiles = infer(source, self.worker, guard=guard)
                guard()
                matches = merge(source, matches, tiles, obstacle_only=obstacle_only)
                guard()
        candidates = [Candidate(c, m) for c, _, m in matches]
        # Rims give calibrated image anchors. Never unproject the SAM silhouette centroid.
        candidates = exclusive(candidates)
        if self.profile == ADV45 and carried_uid is None:
            self.camera.check_coverage(source, candidates)
        paired = {}
        for rim in rims:
            targets = estimate_tabletop_targets([rim], placed)
            if not targets:
                continue
            region = rim.mask
            minimum = 0.35 * cv2.countNonZero(region.view(np.uint8))
            ids = [
                i
                for i, c in enumerate(candidates)
                if c.color == rim.color
                and cv2.countNonZero((region & c.mask).view(np.uint8)) >= minimum
            ]
            if len(ids) != 1 or ids[0] in paired:
                raise Reobserve("merged or unsupported rim")
            paired[ids[0]] = targets[0]
        visible = self.tracker.update(candidates)
        if len(visible) != len(candidates):
            raise Reobserve("ambiguous tracks")
        result = []
        tops = columns(visible, carried_uid, elevated=self.profile == ADV45)
        indices = {candidate: i for i, candidate in enumerate(candidates)}
        for uid, ob in visible.items():
            i = indices[self.tracker.origins[uid]]
            if uid == carried_uid:
                # Keep it in current observations for grip checks, never as a table obstacle.
                continue
            if KINDS[ob.color] == "bowl" and uid not in tops:
                if i in paired:
                    raise Reobserve("lower bowl has a competing rim")
                continue
            bottom, layers = tops.get(uid, (None, 1))
            if self.profile == ADV45:
                target = self.camera.table_target(source, ob, placed, bottom=bottom)
                if target is None:
                    continue
            else:
                if i not in paired:
                    if estimate_tabletop_targets([candidates[i]], placed):
                        raise Reobserve("SAM-only object")
                    continue
                target = paired[i]
                target.uid = target.track_id = uid
                target.mask = ob.mask
            if layers > target.est_level + 1:
                # A shorter obstacle would leave observed layers unprotected.
                raise Reobserve("projected height below observed layers")
            result.append(
                Viewed(
                    **vars(target),
                    tick=tick,
                    profile=self.profile,
                    pickable=layers == target.est_level + 1 and i not in obstacle_only,
                )
            )
        if self.clock() - start > self.budget or tick != current_tick():
            raise Reobserve("expired association")
        from .evidence import Instances

        self.instances = Instances(tick, visible, self.profile)
        return result


def dispatch(targets, placed, *, defer_order=False):
    """Only exposed, RGB-confirmed tops enter the DP. Rescan after each transfer."""
    if len({(t.tick, t.profile) for t in targets}) != 1:
        raise Reobserve("mixed observation times")
    if BASKET_PROFILE != "farther" or not targets:
        raise Reobserve("wrong layout or empty scan")
    for c in KINDS:
        if sum(t.color == c for t in targets) + len(placed.get(c, [])) > 4:
            raise Reobserve("excess V1 count")
    for i, t in enumerate(targets):
        if t.kind != KINDS[t.color] or not 0 <= t.est_level <= 3:
            raise Reobserve("invalid family")
        for u in targets[:i]:
            if np.hypot(t.est_x - u.est_x, t.est_y - u.est_y) < 0.06:
                raise Reobserve("overlapping source columns")
    heights = None
    if targets[0].profile == ADV45:
        heights = {}
        for t in targets:
            expected = (
                0.097 if t.kind == "cup" else 0.054 + t.est_level * L.BOWL_STACK_STEP
            )
            if (t.kind == "cup" and t.est_level != 0) or not np.isclose(
                t.est_height, expected, atol=1e-6, rtol=0
            ):
                raise Reobserve("inconsistent exposed height")
            heights[t.uid] = expected
    items = [Item(t.uid, t.color, t.est_x, t.est_y) for t in targets]
    # The slot-aware DP runs once, after occupied columns are resolved.
    ep = (
        Episode(items, mode="fixed")
        if defer_order
        else exposed_episode(items, heights=heights)
    )
    ep.placed = {c: list(ids) for c, ids in placed.items()}
    for c in ("orange", "white"):
        ep.cup_columns[c] = cup_slot_columns(
            c, len(placed.get(c, [])) + sum(t.color == c for t in targets)
        )
    ep.white_slots = ep.cup_columns["white"]
    return ep


@dataclass(frozen=True)
class Guide:
    tick: int
    cue: Cue
    mask: np.ndarray
    arcs: tuple = ()
    point: tuple = ()
    axis: tuple = ()
    choice: int | None = None
    profile: str = BASE
    rim: tuple = ()
    axis_width: int = 2

    def render(self, front, tick, cue):
        if self.tick != tick or self.cue != cue or cue.text not in COMMANDS:
            raise Reobserve("stale prompt")
        out = frame(front, cue, {cue.target: self.mask})
        if self.choice is not None:
            if not cue.text.startswith("Pick") or self.choice not in self.arcs:
                raise Reobserve("unverified point")
            a, b = np.rint(self.axis).astype(int)
            if self.rim:
                if self.profile != ADV45:
                    raise Reobserve("mouth camera mismatch")
                cup = cue.text == "Pick the cup."
                mouth.draw(out, front, self.mask, self.rim, cup, self.arcs)
                cv2.line(out, tuple(a), tuple(b), mouth.DARK, 3, cv2.LINE_AA)
                cv2.line(out, tuple(a), tuple(b), (255, 255, 255), 1, cv2.LINE_AA)
            else:
                if self.axis_width not in (2, 3):
                    raise Reobserve("invalid axis width")
                cv2.line(out, tuple(a), tuple(b), (255, 224, 20), self.axis_width)
            cv2.circle(
                out, tuple(np.rint(self.point).astype(int)), 3, (255, 100, 10), -1
            )
        return out


def destination(tick, cue, support=None, *, profile=BASE):
    if cue.text.startswith("Pick") or cue.slot not in SLOTS:
        raise Reobserve("wrong destination")
    if cue.text == "Stack the bowl." and cue.level not in (1, 2, 3):
        raise Reobserve("invalid stack level")
    mask = optics(profile).destination_mask(cue)
    if cue.level:
        if (
            support is None
            or support.tick != tick
            or support.profile != profile
            or support.uid != cue.target
            or support.color != cue.slot.split("/")[1]
            or not support.mask.any()
        ):
            raise Reobserve("unknown stack support")
        # Only a fresh, visible stack at the locked slot may authorize stacking.
        sx, sy = SLOTS[cue.slot]
        if np.hypot(support.est_x - sx, support.est_y - sy) > 0.025:
            raise Reobserve("stack moved")
        mask = support.mask
    return Guide(tick, cue, mask, profile=profile)


def contact_candidates(tick, cue, target, others, placed, previous=0.0, exclude=()):
    """Rank feasible rim directions before committing. 'placed' contains occupied slots."""
    if (
        not target.pickable
        or target.tick != tick
        or target.uid != cue.target
        or cue.uid != cue.target
        or cue.slot.split("/")[1] != target.color
    ):
        raise Reobserve("wrong identity")
    project_point = optics(target.profile).project_point
    if any(t.profile != target.profile for t in others):
        raise Reobserve("mixed front cameras")
    cup = target.kind == "cup"
    xy = np.array([target.est_x, target.est_y])
    z = L.TABLE_Z + (0.097 if cup else 0.054) + target.est_level * L.BOWL_STACK_STEP
    p = xy + NORMAL * (0.033 if cup else 0.057)
    uv = np.array([project_point(*a, z) for a in p])
    x, y = np.rint(uv).astype(int).T
    support = cv2.dilate(target.mask.view(np.uint8), np.ones((5, 5), np.uint8))
    feasible = (x >= 0) & (x < 640) & (y >= 0) & (y < 480)
    feasible &= support[y.clip(0, 479), x.clip(0, 639)] > 0
    reach = np.linalg.norm(p - L.ROBOT_XY, axis=1)
    feasible &= reach <= L.REACH_RADIUS
    if cup:
        feasible &= np.sin(np.deg2rad(55) - ANGLES) <= 0.65
        # Look for a handle protruding past the projected mouth on either side.
        # A visible extension vetoes that side even if the nominal spawn yaw differs.
        x0, y0, w, h = cv2.boundingRect(target.mask.view(np.uint8))
        center = project_point(*xy, z)[0]
        half = (uv[:, 0].max() - uv[:, 0].min()) / 2
        if center - x0 > half * 1.32:
            feasible &= uv[:, 0] >= center - 0.55 * half
        if x0 + w - 1 - center > half * 1.32:
            feasible &= uv[:, 0] <= center + 0.55 * half
        if cue.slot in placed.get(target.color, []):
            raise Reobserve("occupied cup slot")
    for index in exclude:
        feasible &= abs((np.arange(24) - index + 12) % 24 - 12) > 1
    gap = np.full(24, 0.08)
    obs = build_pure_rgb_obstacles(others, active_uid=target.uid, placed=placed)
    for o in obs:
        for spread, width, margin in [(0.028, 0.012, 0.017), (0.098, 0.026, 0.018)]:
            if spread > 0.05 and o.top_z < z + 0.055:
                continue
            d = np.array([o.x, o.y]) - p
            a = np.maximum(0, abs((d * NORMAL).sum(1)) - spread)
            b = np.maximum(0, abs((d * TANGENT).sum(1)) - width)
            gap = np.minimum(gap, np.hypot(a, b) - o.radius - margin)
    feasible &= gap >= 0.003
    cost = (
        0.45 * np.maximum(0, reach - 0.66)
        - gap
        + 0.004 * abs((ANGLES - previous + np.pi / 2) % np.pi - np.pi / 2)
    )
    arcs = tuple(map(int, np.flatnonzero(feasible)))
    for k in np.argsort(cost, kind="stable"):
        if feasible[k]:
            axis = tuple(
                project_point(*(p[k] + d * NORMAL[k]), z) for d in (-0.028, 0.028)
            )
            yield (
                Guide(
                    tick,
                    cue,
                    target.mask,
                    arcs,
                    tuple(uv[k]),
                    axis,
                    int(k),
                    target.profile,
                    mouth.center(target) if target.profile == ADV45 else (),
                ),
                np.r_[p[k], z],
                ANGLES[k],
            )


def cup_half_width(target, others):
    """Bound lateral extent from a complete isolated RGB silhouette, in metres.

    Only for vertical lift or descent at unchanged yaw. Missing, rim-only,
    cropped or touching masks keep the original full handle radius.
    """
    fallback = 0.056
    if target.kind != "cup" or not target.track_id or target.uid != target.track_id:
        return fallback
    mask = target.mask.view(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    if min(x, y, 640 - x - w, 480 - y - h) < 3 or w < 20 or h < 20:
        return fallback
    roi = mask[y : y + h, x : x + w]
    if cv2.connectedComponents(roi)[0] != 2 or cv2.countNonZero(roi) < 0.55 * w * h:
        return fallback
    padded = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    if any(o.uid != target.uid and np.any(padded & o.mask) for o in others):
        return fallback
    project = optics(target.profile).project_point
    cx, cy = target.est_x, target.est_y
    # Require support for both sides of the body and most of its vertical span.
    for dz in (0.018, 0.048, 0.087):
        for dx in (-0.024, 0.0, 0.024):
            u, v = np.rint(project(cx + dx, cy, L.TABLE_Z + dz)).astype(int)
            if not (0 <= u < 640 and 0 <= v < 480 and mask[v, u]):
                return fallback

    # Intersect the known depth/height interval with the two vertical image
    # planes at the mask edges. At constant X the extrema are at the corners.
    # Two pixels cover rasterization. Keep the measured body half-width floor.
    def contains(width):
        # A point beyond this X bound lies in a circular cap of the
        # unchanged 56 mm handle radius. Bound its remaining depth exactly.
        span = np.sqrt(fallback**2 - width**2) if target.profile == ADV45 else fallback
        for dy in (-span, span):
            for dz in (0.0, 0.097):
                left = project(cx + width, cy + dy, L.TABLE_Z + dz)[0]
                right = project(cx - width, cy + dy, L.TABLE_Z + dz)[0]
                if left > x - 2 or right < x + w + 1:
                    return False
        return True

    for mm in range(41, 56):
        if contains(mm / 1000):
            return mm / 1000
    return fallback
