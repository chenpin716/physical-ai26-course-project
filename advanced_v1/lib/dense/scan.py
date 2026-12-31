"""Additional stationary current-frame pass, using the same SAM calls and the raw RGB."""

from time import monotonic
import cv2
import numpy as np
from camera.adv45 import VIEW, L, check_arm, check_coverage, silhouette_rim
from camera.refine import overlap
from camera import bowl_tiles
from camera import ADV45
from color16.tracker import Candidate
from refine.scan import Current, rect
from hybrid.columns import exclusive
from hybrid.vision import Reobserve, Viewed, dispatch
from .echo import contradicted
from .arc import ring, edge_map, peaks, evaluate, sample


def cup_fit(rgb, m, c):
    x, y, w, h = rect(m)
    try:
        return silhouette_rim(rgb, m, c, y + h)
    except Reobserve:
        if not 30 <= w <= 50 or h < 40:
            raise
    # A handle can extend the silhouette beyond the mouth. Fit the upper chord
    # with each lateral edge eroded separately, retaining the original SAM mask.
    fits = []
    for start in [x, x + w - 2]:
        clip = m.copy()
        clip[:, start : start + 2] = False
        try:
            fits.append(silhouette_rim(rgb, clip, c, y + h))
        except Reobserve:
            pass
    if not fits or any(np.linalg.norm(f[0] - fits[0][0]) > 0.005 for f in fits):
        raise Reobserve("uncertain cup mouth")
    return fits[0]


def visible_mask(edge, xyz, drop):
    # Snap the apparent silhouette to current image edges along each ray.
    top = ring(L.BOWL_RADIUS)
    top[:49, 2] -= drop * np.clip(top[:49, 1] / 0.02, 0, 1)
    centre = VIEW.project(xyz) - 0.5
    rays = VIEW.project(xyz + top) - 0.5 - centre
    scales = np.linspace(0.92, 1.06, 8)
    points = centre + rays[:, None] * scales[:, None]
    strength = sample(edge, points) - abs(scales - 1) * 4
    polygon = points[np.arange(len(top)), strength.argmax(1)]
    mask = np.zeros(edge.shape, "u1")
    cv2.fillPoly(mask, [np.rint(polygon).astype("i")], 1)
    return mask.view(bool)


def shadow(gray, raw, x, y, fit, *, corroborated=False):
    # Isolated bowls can shade the immediately adjacent strip. Follow
    # the same table away from the base, rejecting another lip or foreground.
    if fit[1] != "gray" and not (corroborated and fit[1] == "black"):
        return False
    if not independent_rim(raw, fit):
        return False
    zone = np.s_[y + 4 : y + 23, x - 11 : x + 12]
    strip = gray[zone]
    if strip.shape != (19, 23) or raw[0][2][zone].any():
        return False
    lower = np.percentile(strip, 25, axis=1)
    return bool(
        np.percentile(strip[-7:], 25) >= 145
        and lower[-1] > lower[0]
        and np.all(np.diff(lower) >= -2)
        and np.max(np.abs(np.diff(strip.astype(float), axis=0))) < 22
    )


def column(edge, gray, cups, options, raw=(), *, corroborated=False):
    fits = []
    for score, k, uv, xyz, rear, front, sides, foot in options:
        if (
            score < 0.66
            or rear < 0.43
            or min(sides) < 0.50
            or foot < 0.48
            or xyz[1] - L.SPAWN_Y_MIN < L.BOWL_RADIUS - 0.009
        ):
            continue
        u, v = np.floor(uv).astype(int)
        x, y = np.rint(VIEW.project([xyz[0], xyz[1] + 0.038, L.TABLE_Z])).astype(int)
        if cups[y - 5 : y + 5, x - 11 : x + 12].mean() > 0.15:
            continue
        # The outermost edge must touch the light tabletop, not a lower lip.
        table = gray[y + 4 : y + 11, x - 11 : x + 12]
        wall = np.median(gray[v + 24 : v + 30, u - 11 : u + 12])
        if 65 <= wall <= 85:
            continue
        c = "black" if wall < 65 else "gray"
        mask = visible_mask(edge, xyz, 0.018)
        if (cups & mask).sum() > 0.025 * mask.sum():
            continue
        fit = (score, c, mask, xyz, k)
        if np.percentile(table, 25) < 145 and not shadow(
            gray, raw, x, y, fit, corroborated=corroborated
        ):
            continue
        fits.append(fit)
    if not fits:
        return None
    if len(fits) > 1 and fits[0][0] - fits[1][0] < 0.04:
        raise Reobserve("two plausible base levels")
    return fits[0]


def independent_rim(raw, fit):
    # An isolated SAM silhouette can propose a centre when the coarse
    # fixed-size ellipse is weak. Still require the full column fit.
    score, color, mask, _, level = fit
    if len(raw) != 1 or level != 0 or score < 0.75:
        return False
    label, confidence, source = raw[0]
    return (
        label == color
        and confidence >= 0.8
        and (mask & source).sum() >= 0.90 * (mask | source).sum()
    )


def corroborate(rgb, raw, cache, *, fusion=False):
    # Only reuse the current frame's already-computed tile masks.
    if len(raw) != 1 or raw[0][0] not in ("black", "gray"):
        return None
    color, full_score, mask = raw[0]
    if (not fusion and color != "gray") or (fusion and full_score < 0.8):
        return None

    class Cached:
        def infer(self, crop, prompts, threshold):
            return cache.get(
                (crop.shape, tuple(prompts), threshold, crop.tobytes()), ()
            )

    agreement = 0.98 if fusion else 0.95
    found = bowl_tiles.infer(rgb, Cached())
    votes = {}
    for label, confidence, tile, x in found:
        if (
            label not in ("bowl", color)
            or (tile & mask).sum() < agreement * (tile | mask).sum()
        ):
            return None
        votes.setdefault(x, {})[label] = confidence
    for scores in votes.values():
        if fusion:
            # Both prompts must agree with the full-frame silhouette. Require
            # a confident colour and joint support from the generic prompt.
            if (
                scores.get(color, 0) >= 0.8
                and scores[color] * scores.get("bowl", 0) >= 0.8**2
            ):
                return [(color, min(full_score, scores[color]), mask)]
            continue
        if min(scores.get("bowl", 0), scores.get("gray", 0)) >= 0.8:
            return [("gray", scores["gray"], mask)]
    return None


def contrast_fit(rgb, gray, raw, cache, *, original=None):
    fusion = original is not None
    evidence = corroborate(rgb, raw, cache, fusion=fusion)
    if not evidence:
        return None
    # Correct local contrast only for edge localization. Check wall tone,
    # table brightness, coverage and all later observations in the original.
    clahe = cv2.createCLAHE(1.5, (8, 6))
    edge = edge_map(cv2.merge([clahe.apply(c) for c in cv2.split(rgb)]))
    if fusion:
        # CLAHE alone can displace a weak rim. Use both gradient maps but
        # keep colour, table support and occlusion tests on unmodified RGB.
        edge = 0.5 * (edge + original)
    mask = evidence[0][2]
    fits = []
    for x, y, strength in peaks(edge):
        if strength < 0.54 or not mask[y, x]:
            continue
        fit = column(
            edge,
            gray,
            np.zeros_like(mask),
            evaluate(edge, x, y),
            evidence,
            corroborated=fusion,
        )
        if fit is not None and independent_rim(evidence, fit):
            fits.append(fit)
    if len(fits) == 1:
        return fits[0]
    return None


def rebuild(rgb, raw, tick, cache=None):
    if not raw:
        raise Reobserve("missing SAM observation")
    picks = []
    cover = []
    fragments = []
    for c, s, m in sorted(raw, key=lambda a: -a[1]):
        if (
            c not in ("black", "gray", "orange", "white")
            or not 0.55 <= s <= 1
            or m.shape != rgb.shape[:2]
            or m.dtype != bool
            or not m.any()
        ):
            raise Reobserve("invalid SAM proposal")
        x, y, w, h = rect(m)
        if y + h < 277:
            continue
        if c in ("black", "gray"):
            fragments.append((c, m))
            continue
        if any(c == a and overlap(m, b) > 0.9 for a, b, *_ in picks):
            continue
        try:
            xy, k, height = cup_fit(rgb, m, c)
        except Reobserve:
            fragments.append((c, m))
            continue
        picks.append((c, m, xy, k, height))
        cover.append(Candidate(c, m))
    cups = np.zeros(rgb.shape[:2], bool)
    for _, mask, *_ in picks:
        cups |= mask
    edge = edge_map(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bowls = []
    for x, y, strength in peaks(edge):
        if (
            strength < 0.54
            and (
                len(raw) != 1
                or raw[0][0] not in ("black", "gray")
                or not raw[0][2][y, x]
            )
        ) or cups[y - 10 : y + 11, x - 10 : x + 11].mean() > 0.25:
            continue
        if any(abs(x - uv[0]) < 25 and 0 <= y - uv[1] < 57 for uv in bowls):
            continue
        fit = column(edge, gray, cups, evaluate(edge, x, y), raw)
        if fit is None or (strength < 0.54 and not independent_rim(raw, fit)):
            continue
        score, c, m, xyz, k = fit
        uv = VIEW.project(xyz)
        if any(np.linalg.norm(uv - z) < 45 for z in bowls):
            continue
        bowls.append(uv)
        # Cover the column for missing-object checks, but expose only the top mask.
        support = visible_mask(edge, xyz, 0.018 + k * L.BOWL_STACK_STEP)
        hull = cv2.convexHull(cv2.findNonZero((support | m).view("u1")))
        outer = np.zeros_like(gray)
        cv2.fillConvexPoly(outer, hull, 1)
        cover.append(Candidate(c, outer.view(bool)))
        picks.append((c, m, xyz[:2], k, 0.054 + k * L.BOWL_STACK_STEP))
    if not bowls and cache:
        fit = contrast_fit(rgb, gray, raw, cache)
        if fit is None:
            fit = contrast_fit(rgb, gray, raw, cache, original=edge)
        if fit is not None:
            _, c, m, xyz, k = fit
            cover.append(Candidate(c, m))
            picks.append((c, m, xyz[:2], k, 0.054))
            bowls.append(VIEW.project(xyz))
    if not bowls:
        raise Reobserve("no supported columns")
    union = np.logical_or.reduce([p.mask for p in cover])
    for c, mask in fragments:
        if union[mask].mean() >= 0.78:
            continue
        if not contradicted(gray, mask, c, picks):
            raise Reobserve("unexplained SAM region")
        # Explain only the pixels of the contradicted SAM region. It is never
        # a target, grip surface, obstacle, or part of a neighbouring mask.
        cover.append(Candidate(c, mask))
    check_coverage(rgb, cover)
    result = []
    for i, ((c, m, xy, k, h), clean) in enumerate(
        zip(picks, exclusive([Candidate(c, m) for c, m, *_ in picks]), strict=True)
    ):
        uid = f"c{tick}_{i}"
        u, v = VIEW.project([*xy, L.TABLE_Z + h])
        result.append(
            Viewed(
                uid,
                c,
                "cup" if c in ("orange", "white") else "bowl",
                clean.mask,
                u,
                v,
                *xy,
                h,
                k,
                uid,
                tick,
                ADV45,
                True,
            )
        )
    if sum(t.est_level + 1 for t in result if t.kind == "bowl") > 8:
        raise Reobserve("excess column height")
    dispatch(result, {}, defer_order=True)
    return result


class Dense(Current):
    def infer(self, rgb, prompts, threshold):
        rows = super().infer(rgb, prompts, threshold)
        if rgb.shape == (480, 640, 3):
            self.full = rows
        elif tuple(prompts) == tuple(bowl_tiles.PROMPTS):
            self.tiles[(rgb.shape, tuple(prompts), threshold, rgb.tobytes())] = rows
        return rows

    def scan_table(self, rgb, q, tick, occupied, clock):
        # One rescue per new reservation. Empty-hand retries cannot reuse the fallback.
        count = sum(map(len, occupied.values()))
        eligible = count == getattr(self, "_last_count", -1) + 1
        self.full = None
        self.tiles = {}
        self.rescued = False
        start = monotonic()
        source = rgb.copy()
        try:
            try:
                result = super().scan_table(rgb, q, tick, occupied, clock)
                if result:
                    dispatch(result, occupied, defer_order=True)
                return result
            except Reobserve:
                if not eligible or not self.full:
                    raise
            check_arm(q)

            def guard():
                if (
                    clock() != tick
                    or monotonic() - start > 4
                    or not np.array_equal(source, rgb)
                ):
                    raise Reobserve("expired RGB frame")

            guard()
            targets = rebuild(rgb, self.full, tick, self.tiles)
            bowls = sum(t.est_level + 1 for t in targets if t.kind == "bowl")
            if bowls + sum(len(occupied.get(c, ())) for c in ("gray", "black")) > 8:
                raise Reobserve("invalid remaining column height")
            dispatch(targets, occupied, defer_order=True)
            guard()
            self.rescued = True
            return targets
        finally:
            if self.last == tick:
                self._last_count = count
            self.full = None
            self.tiles.clear()
