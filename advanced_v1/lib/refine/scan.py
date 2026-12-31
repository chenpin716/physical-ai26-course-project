"""Causal fallback for conflicting SAM layers using the visible rim and bottom.
Never label a hidden bowl. Only the exposed surface can receive a pick.
"""

import cv2
import numpy as np
from time import monotonic
from camera.adv45 import check_arm, check_coverage, silhouette_rim, project_point
from camera.bowl_tiles import infer
from camera.refine import overlap
from color16.layout import L
from color16.tracker import Candidate
from hybrid.columns import exclusive
from hybrid.vision import Perception, Reobserve, PROMPTS, Viewed
from camera import ADV45


def rect(mask):
    return cv2.boundingRect(mask.view("u1"))


def rim_evidence(rgb, mask, foot=None):
    # The inside of a dark bowl can be bright from reflections. Sample the lower
    # wall of the exposed lip instead, and locate the footprint independently.
    x, y, w, h = rect(mask)
    if not 50 <= w <= 77 or h < 0.78 * w:
        raise Reobserve("no supported upper wall")
    mid = x + w // 2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    white = np.percentile(gray[360:396, 100:540], 80)
    wall = gray[y + round(0.68 * w) : y + round(0.86 * w), mid - 13 : mid + 14]
    tone = np.percentile(wall, 30)
    if tone < 75:
        color = "black"
    elif tone > 86:
        color = "gray"
    else:
        raise Reobserve("ambiguous exposed rim")
    band = gray[y + round(0.5 * w) : y + round(1.65 * w), mid - 12 : mid + 13]
    marked = np.flatnonzero(np.median(band, axis=1) < 0.72 * white)
    if not len(marked):
        raise Reobserve("missing footprint")
    bottom = y + round(0.5 * w) + int(marked[-1]) + 1
    if foot is not None and bottom - foot > 4:
        # The cast shadow can add a false stack level. An observed bottom
        # followed by a smooth fade into the table is not another rim.
        tail = np.median(gray[foot - 4 : bottom + 3, mid - 12 : mid + 13], axis=1)
        edge = np.diff(tail)
        if edge[:5].max() >= 12 and edge[5:].min() >= -2 and edge[5:].max() < 12:
            bottom = foot
    return color, bottom


def cross_check(rgb, t):
    if t.kind == "cup":
        return
    color, bottom = rim_evidence(rgb, t.mask)
    if (
        color != t.color
        or abs(project_point(t.est_x, t.est_y + 0.038, L.TABLE_Z)[1] - bottom) > 4
    ):
        raise Reobserve("rim disagreement")


def reconcile(rgb, matches, tick):
    cups = []
    groups = []
    for c, s, m in sorted(matches, key=lambda x: -x[1]):
        if (
            m.shape != rgb.shape[:2]
            or m.dtype != bool
            or not m.any()
            or not 0.55 <= s <= 1
        ):
            raise Reobserve("invalid SAM response")
        x, y, w, h = rect(m)
        if (
            y + h < 277
        ):  # Basket reflections end above the nearest valid source footprint.
            continue
        if c in ("orange", "white"):
            if not any(c == k and overlap(m, n) > 0.9 for k, n in cups):
                cups.append((c, m))
            continue
        if c not in ("black", "gray", "bowl") or not 42 <= w <= 83:
            raise Reobserve("ambiguous bowl proposal")
        nearby = [g for g in groups if abs(g[0][0] - (x + w / 2)) < 0.24 * w]
        if len(nearby) > 1:
            raise Reobserve("ambiguous SAM column")
        if not nearby:
            groups.append([])
            nearby = groups[-1:]
        nearby[0].append((x + w / 2, y, y + h, c, s, m))
    picks = []
    coverage = [Candidate(c, m) for c, m in cups]
    for group in groups:
        foot = max(r[2] for r in group)
        top = min(r[1] for r in group)
        support = np.logical_or.reduce([r[5] for r in group])
        options = []
        for _, y, end, c, s, m in group:
            if y > top + 3 or end - y < 42:
                continue
            try:
                label, bottom = rim_evidence(rgb, m, foot)
                # Permit a missing SAM band only with a contiguous RGB footprint.
                if foot > bottom + 6 or bottom - foot > 38:
                    continue
                x, y, w, h = rect(m)
                if h > w * 1.02:
                    m = m.copy()
                    m[y + round(0.91 * w) :] = False
                xy, level, height = silhouette_rim(rgb, m, label, bottom)
                if (
                    c != label
                    and c != "bowl"
                    and not any(
                        o[3] in (label, "bowl") and overlap(m, o[5]) > 0.72
                        for o in group
                    )
                ):
                    continue
            except Reobserve:
                continue
            options.append((s, label, m, xy, level, height))
        if not options or len({(o[1], o[4]) for o in options}) != 1:
            raise Reobserve("unverified top")
        _, color, mask, xy, level, height = max(options, key=lambda x: x[0])
        if any(np.linalg.norm(o[3] - xy) > 0.009 for o in options):
            raise Reobserve("inconsistent rim fits")
        coverage.append(Candidate(color, support))
        picks.append((color, mask, xy, level, height))
    for c, m in cups:
        x, y, w, h = rect(m)
        xy, level, height = silhouette_rim(rgb, m, c, y + h)
        picks.append((c, m, xy, level, height))
    check_coverage(rgb, coverage)
    clean = exclusive([Candidate(c, m) for c, m, *_ in picks])
    result = []
    for i, ((c, _, xy, level, height), candidate) in enumerate(
        zip(picks, clean, strict=True)
    ):
        if xy[1] < L.SPAWN_Y_MIN:
            raise Reobserve("unconfirmed basket object")
        uid = f"v{tick}_{i}"
        u, v = project_point(*xy, L.TABLE_Z + height)
        result.append(
            Viewed(
                uid,
                c,
                "cup" if c in ("orange", "white") else "bowl",
                candidate.mask,
                u,
                v,
                *xy,
                height,
                level,
                uid,
                tick,
                ADV45,
                True,
            )
        )
    return result


class Current:
    def __init__(self, worker):
        self.worker = worker
        self.sensor = Perception(self, None, 4, profile=ADV45)
        self.last = -1
        self.fallbacks = 0

    def infer(self, rgb, prompts, threshold):
        # At most one full image and two known crops for this observation.
        key = rgb.shape, tuple(prompts), threshold, rgb.tobytes()
        if key not in self.cache:
            self.cache[key] = list(self.worker.infer(rgb, prompts, threshold))
        return self.cache[key]

    def scan_table(self, rgb, q, tick, occupied, clock):
        if (
            tick <= self.last
            or clock() != tick
            or rgb.shape != (480, 640, 3)
            or rgb.dtype != np.uint8
        ):
            raise Reobserve("stale source")
        check_arm(q)
        self.last = tick
        start = monotonic()
        self.cache = {}
        source = rgb.copy()

        def guard():
            if (
                clock() != tick
                or monotonic() - start > 4
                or not np.array_equal(source, rgb)
            ):
                raise Reobserve("expired RGB frame")

        try:
            try:
                result = self.sensor.scan_table(rgb, q, tick, occupied, clock)
                for t in result:
                    cross_check(rgb, t)
                if not all(t.pickable for t in result):
                    raise Reobserve("unresolved layer")
            except Reobserve:
                guard()
                self.fallbacks += 1
                full = self.infer(rgb, PROMPTS, 0.55)
                tiles = infer(rgb, self, guard=guard)
                result = reconcile(
                    rgb, full + [(c, s, m) for c, s, m, _ in tiles], tick
                )
            for target in result:
                if target.kind != "bowl" or not target.est_level:
                    continue
                # An overlapping cup can look like the shadow of another layer.
                x, y = map(
                    round, project_point(target.est_x, target.est_y + 0.038, L.TABLE_Z)
                )
                if any(
                    t.kind == "cup"
                    and t.mask[y - 5 : y + 4, x - 10 : x + 11].mean() > 0.20
                    for t in result
                ):
                    raise Reobserve("occluded column foot")
            guard()
            return result
        finally:
            self.cache.clear()


def removed(before, after, uid):
    """Re-identify a column by its physical footprint. A revealed layer may have a different colour."""
    used = set()
    if sum(1 for t in before if t.uid == uid) != 1:
        raise Reobserve("unknown source")
    for t in before:
        level = t.est_level - int(t.uid == uid)
        if level < 0:
            continue
        possible = [
            u
            for u in after
            if u.est_level == level
            and u.kind == t.kind
            and (t.uid == uid or u.color == t.color)
            and np.hypot(u.est_x - t.est_x, u.est_y - t.est_y) < 0.024
        ]
        if len(possible) != 1 or possible[0].uid in used:
            raise Reobserve("source column moved or extra lift")
        used.add(possible[0].uid)
    if len(used) != len(after):
        raise Reobserve("unexpected object after lift")
