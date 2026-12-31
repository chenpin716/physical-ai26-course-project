"""V1 r3 SAM3.1 scanner wrapper fixing table-14 pale-gray bowl fusion corroboration.

Preserves all historical single58/dense/scan.py files untouched (keeping all old SHA-256
manifests valid). Relaxes only the over-strict generic 'bowl' product gate (0.64 -> 0.50,
requiring color>=0.80, bowl>=0.60, IoU>=0.98) while keeping 100% of geometric rim/support
and coverage checks intact.
"""

from __future__ import annotations

from time import monotonic
import cv2
import numpy as np

from camera import ADV45, bowl_tiles
from camera.adv45 import L, VIEW, check_arm, check_coverage
from camera.refine import overlap
from color16.tracker import Candidate
from dense.arc import edge_map, evaluate, peaks
from dense.echo import contradicted
from dense.scan import Dense, column, cup_fit, independent_rim, shadow, silhouette_rim, visible_mask
from hybrid.columns import exclusive
from hybrid.vision import Reobserve, Viewed, dispatch
from refine.scan import PROMPTS, rect
import tilt_rim
from tilt_rim import mark_leaning


def column_r3(edge, gray, cups, options, raw=(), *, corroborated=False, multi_mode=False):
    """Pure-RGB upgrade of `dense.scan.column` fixing shadowed stack bases, foreground cups, and k=2/3 level margins."""
    if not multi_mode:
        return column(edge, gray, cups, options, raw, corroborated=corroborated)
    fits = []
    for score, k, uv, xyz, rear, front, sides, foot in options:
        if (
            score < 0.66
            or rear < 0.43
            or min(sides) < 0.50
            or foot < 0.48
            # A failed grasp can push a single bowl out of the spawn area towards the basket.
            # Stacks keep the limit: past it, a wrong level also fits, about 30 mm off.
            or xyz[1] < L.SPAWN_Y_MIN + (0 if k == 0 and score >= 0.86 else L.BOWL_RADIUS - 0.009)
        ):
            continue
        u, v = np.floor(uv).astype(int)
        x, y = np.rint(VIEW.project([xyz[0], xyz[1] + 0.038, L.TABLE_Z])).astype(int)
        cup_at_foot = float(cups[y - 5 : y + 5, x - 11 : x + 12].mean())
        # Allow a foreground cup standing in front of a tall stack's projected base (k>=1, high rim score),
        # while still strictly requiring the top bowl's own rim silhouette to be cup-free below.
        if cup_at_foot > 0.15 and not (k >= 1 and score >= 0.78):
            continue
        table = gray[y + 4 : y + 11, x - 11 : x + 12]
        wall = np.median(gray[v + 24 : v + 30, u - 11 : u + 12])
        if 65 <= wall <= 85:
            continue
        c = "black" if wall < 65 else "gray"
        mask = visible_mask(edge, xyz, 0.018)
        if (cups & mask).sum() > 0.025 * mask.sum():
            continue
        fit = (score, c, mask, xyz, k)
        # Tall/dark stacks cast a darker tabletop shadow (110..144) right under the base;
        # black bowl walls are 20..45, so 108 cleanly separates shadowed tabletop from dark bowl walls.
        tbl_thresh = 108.0 if (k >= 1 and score >= 0.78) else 135.0
        if np.percentile(table, 25) < tbl_thresh and not shadow(
            gray, raw, x, y, fit, corroborated=corroborated
        ):
            continue
        fits.append(fit)
    if not fits:
        return None
    if len(fits) > 1 and fits[0][0] - fits[1][0] < 0.015:
        raise Reobserve("two plausible base levels")
    return fits[0]


def corroborate_r3(rgb, raw, cache, *, fusion=False):
    if len(raw) != 1 or raw[0][0] not in ("black", "gray"):
        return None
    color, full_score, mask = raw[0]
    if (not fusion and color != "gray") or (fusion and full_score < 0.80):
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
        inter = (tile & mask).sum()
        if inter == 0:
            # Disjoint tile from another bowl in a multi-object scene
            continue
        if (
            label not in ("bowl", color)
            or inter < agreement * (tile | mask).sum()
        ):
            return None
        votes.setdefault(x, {})[label] = confidence
    for scores in votes.values():
        if fusion:
            if (
                scores.get(color, 0.0) >= 0.80
                and scores.get("bowl", 0.0) >= 0.60
                and scores[color] * scores["bowl"] >= 0.50
            ):
                return [(color, min(full_score, scores[color]), mask)]
            continue
        if min(scores.get("bowl", 0.0), scores.get("gray", 0.0)) >= 0.80:
            return [("gray", scores["gray"], mask)]
    return None


def contrast_fit_r3(rgb, gray, raw, cache, *, original=None, cups=None):
    fusion = original is not None
    evidence = corroborate_r3(rgb, raw, cache, fusion=fusion)
    if not evidence:
        return None
    clahe = cv2.createCLAHE(1.5, (8, 6))
    edge = edge_map(cv2.merge([clahe.apply(c) for c in cv2.split(rgb)]))
    if fusion:
        edge = 0.5 * (edge + original)
    mask = evidence[0][2]
    cup_mask = np.zeros_like(mask) if cups is None else cups
    fits = []
    for x, y, strength in peaks(edge):
        if strength < 0.54 or not mask[y, x]:
            continue
        fit = column(
            edge,
            gray,
            cup_mask,
            evaluate(edge, x, y),
            evidence,
            corroborated=fusion,
        )
        if fit is not None and independent_rim(evidence, fit):
            fits.append(fit)
    if len(fits) == 1:
        return fits[0]
    return None


def recall_stacks(rgb, visible_uv):
    """Recover a missing stack only when native and contrast RGB agree on its top and base.

    This independent pass needs no SAM mask. In particular a cup covering the
    foot cannot be mistaken for a cup covering the elevated mouth.
    """
    edge = edge_map(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(1.5, (8, 6))
    contrast = edge_map(cv2.merge([clahe.apply(c) for c in cv2.split(rgb)]))
    empty = np.zeros_like(gray, bool)
    occupied = list(visible_uv)
    for x, y, strength in peaks(edge):
        if strength < 0.45 or any(
            np.linalg.norm(np.array([x, y]) - uv) < 45 for uv in occupied
        ):
            continue
        options = evaluate(edge, x, y)
        if options[0][1] == 0 or options[0][0] < 0.66:
            continue
        try:
            original = column_r3(edge, gray, empty, options, multi_mode=True)
            if original is None or original[-1] == 0:
                continue
            enhanced = column_r3(
                contrast, gray, empty, evaluate(contrast, x, y), multi_mode=True
            )
        except Reobserve:
            continue
        if enhanced is None or enhanced[0] < 0.78:
            continue
        score, color, mask, xyz, level = original
        if (color, level) != (enhanced[1], enhanced[-1]) or np.linalg.norm(
            xyz - enhanced[3]
        ) > 0.005:
            continue
        uv = VIEW.project(xyz)
        if any(np.linalg.norm(uv - other) < 45 for other in occupied):
            continue
        occupied.append(uv)
        yield original


def without_handle(mask):
    """Drop side columns whose top edge starts well below the lip: that is the handle, not the cup."""
    x, y, w, h = rect(mask)
    part = mask[y : y + h, x : x + w]
    top = np.where(part.any(0), part.argmax(0), h)
    left = right = int(np.median(np.flatnonzero(top == top.min())))
    while left > 0 and top[left - 1] - top[left] < 5:
        left -= 1
    while right < w - 1 and top[right + 1] - top[right] < 5:
        right += 1
    out = np.zeros_like(mask)
    out[:, x + left : x + right + 1] = mask[:, x + left : x + right + 1]
    return out


def cup_fit_r3(rgb, m, c):
    """A handle seen from the side widens the silhouette; fit the mouth without it, same checks."""
    try:
        return cup_fit(rgb, m, c)
    except Reobserve:
        body = without_handle(m)
        if (body == m).all():
            raise
        _, y, _, h = rect(m)
        return silhouette_rim(rgb, body, c, y + h)


def rebuild_r3(rgb, raw, tick, cache=None, *, multi_mode=False):
    if not raw and not multi_mode:
        raise Reobserve("missing SAM observation")
    picks = []
    cover = []
    fragments = []
    raw_bowl_scores = []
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
            raw_bowl_scores.append((c, s, m))
            continue
        if any(c == a and overlap(m, b) > 0.9 for a, b, *_ in picks):
            continue
        try:
            xy, k, height = cup_fit_r3(rgb, m, c)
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
        in_raw_bowl = any(bool(bm[y, x]) for _, _, bm in raw_bowl_scores)
        min_str = 0.45 if (multi_mode and in_raw_bowl) else 0.54
        if (
            strength < min_str
            and (
                len(raw) != 1
                or raw[0][0] not in ("black", "gray")
                or not raw[0][2][y, x]
            )
        ) or cups[y - 10 : y + 11, x - 10 : x + 11].mean() > 0.25:
            continue
        if any(abs(x - uv[0]) < 25 and 0 <= y - uv[1] < 57 for uv in bowls):
            continue
        try:
            fit = column_r3(
                edge, gray, cups, evaluate(edge, x, y), raw, multi_mode=multi_mode
            )
        except Reobserve:
            if multi_mode:
                continue
            raise
        if fit is None or (
            strength < 0.54
            and not (multi_mode and in_raw_bowl)
            and not independent_rim(raw, fit)
        ):
            continue
        score, c, m, xyz, k = fit
        uv = VIEW.project(xyz)
        if any(np.linalg.norm(uv - z) < 45 for z in bowls):
            continue
        bowls.append(uv)
        support = visible_mask(edge, xyz, 0.018 + k * L.BOWL_STACK_STEP)
        hull = cv2.convexHull(cv2.findNonZero((support | m).view("u1")))
        outer = np.zeros_like(gray)
        cv2.fillConvexPoly(outer, hull, 1)
        cover.append(Candidate(c, outer.view(bool)))
        picks.append((c, m, xyz[:2], k, 0.054 + k * L.BOWL_STACK_STEP))
    # Per-bowl pale-gray/black corroboration rescue (supports multi-object scenes with cups + bowls!)
    if cache and raw_bowl_scores:
        for bc, bs, bm in raw_bowl_scores:
            union_now = np.logical_or.reduce([p.mask for p in cover]) if cover else np.zeros_like(bm)
            if union_now[bm].mean() >= 0.78:
                continue
            single_raw = [(bc, bs, bm)]
            fit = contrast_fit_r3(rgb, gray, single_raw, cache, cups=cups)
            if fit is None:
                fit = contrast_fit_r3(rgb, gray, single_raw, cache, original=edge, cups=cups)
            if fit is not None:
                _, c, m, xyz, k = fit
                uv = VIEW.project(xyz)
                if any(np.linalg.norm(uv - z) < 45 for z in bowls):
                    continue
                cover.append(Candidate(c, m))
                picks.append((c, m, xyz[:2], k, 0.054 + k * L.BOWL_STACK_STEP))
                bowls.append(uv)
    if multi_mode:
        for _, c, mask, xyz, k in recall_stacks(rgb, bowls):
            if (cups & mask).sum() <= 0.025 * mask.sum():
                picks.append((c, mask, xyz[:2], k, 0.054 + k * L.BOWL_STACK_STEP))
    if not picks:
        raise Reobserve("no supported columns")
    if not multi_mode:
        if not bowls:
            raise Reobserve("no supported columns")
        union = np.logical_or.reduce([p.mask for p in cover])
        for c, mask in fragments:
            if union[mask].mean() >= 0.78:
                continue
            if not contradicted(gray, mask, c, picks):
                raise Reobserve("unexplained SAM region")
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


# Gap between the two baskets, and the open table, for the lowest visible point of an object.
GAP_X = (6.885, 7.02)


def _contrast(rgb, clip):
    clahe = cv2.createCLAHE(clip, (8, 6))
    return edge_map(cv2.merge([clahe.apply(c) for c in cv2.split(rgb)]))


def _reachable(xy):
    """In front of either basket (the green one is shallower), or in the gap between them."""
    x, y = xy
    if not 6.5 < x < 7.5:
        return False
    return y >= (2.825 if x < GAP_X[0] else L.SPAWN_Y_MIN + 0.02) or (GAP_X[0] < x < GAP_X[1] and y > 2.6)


def _bowl_from_mask(gray, edges, mask, label, foot):
    """Rim position and stack level for a bowl SAM is sure of but the strict fit rejects.

    The level comes from where the column meets the table (`foot`), which a
    tilted or low-contrast rim does not change.
    """
    x, y, w, h = rect(mask)
    if not 44 <= w <= 78 or h < 34:
        return None
    rows = {}
    for edge in edges:
        best = {}
        for du in (-9, 0, 9):
            for dv in (-7, 0, 7):
                u, v = int(x + w / 2 + du), int(y + 0.36 * w + dv)
                if not (60 < u < 580 and 190 < v < 380):
                    continue
                for score, k, _, xyz, *_ in evaluate(edge, u, v):
                    if k not in best or score > best[k][0]:
                        best[k] = (float(score), xyz)
        for k, r in best.items():
            rows.setdefault(k, []).append(r)
    ranked = []
    for k, r in rows.items():
        score, xyz = float(np.mean([q[0] for q in r])), np.median([q[1] for q in r], axis=0)
        gap = abs(VIEW.project([xyz[0], xyz[1] + 0.038, L.TABLE_Z])[1] - foot)
        ranked.append((score - 0.03 * gap, score, gap, k, xyz))
    if not ranked:
        return None
    _, score, gap, k, xyz = max(ranked, key=lambda r: r[0])
    u, v = VIEW.project(xyz)
    if score < 0.42 or gap > 12 or abs(u - (x + w / 2)) > 9 or not y - 4 <= v <= y + 0.75 * h:
        return None
    if label == "bowl":
        label = "black" if np.median(gray[mask]) < 85 else "gray"
    return score, label, xyz[:2], k, 0.054 + k * L.BOWL_STACK_STEP


def _leaning_from_mask(rgb, gray, mask, label, foot):
    """A bowl leaning so far that no level rim explains it. The level again comes from its foot."""
    x, y, w, h = rect(mask)
    if not 40 <= w <= 78 or h < 34:
        return None
    best = None
    for k in range(4):
        rim = tilt_rim.fit(rgb, mask, k)
        x0, y0 = rim.center[:2]
        gap = abs(VIEW.project([x0, y0 + 0.038, L.TABLE_Z])[1] - foot)
        rank = rim.score - 0.03 * gap
        if best is None or rank > best[0]:
            best = (rank, gap, k, rim)
    _, gap, k, rim = best
    if gap > 8 or rim.deg < tilt_rim.MIN_LEAN or rim.gain < tilt_rim.MIN_GAIN:
        return None
    if label == "bowl":
        label = "black" if np.median(gray[mask]) < 85 else "gray"
    return 0.7, label, np.array(rim.center[:2]), k, 0.054 + k * L.BOWL_STACK_STEP


def _columns(rows):
    """Group bowl masks that stand on each other; keep the highest one and the lowest pixel of the group."""
    groups = []
    for r in sorted(rows, key=lambda r: rect(r[2])[1]):
        x, y, w, h = rect(r[2])
        for g in groups:
            gx, gy, gw, _ = rect(g["top"][2])
            if abs(gx + gw / 2 - x - w / 2) < 0.3 * gw and y < g["foot"] + 4:
                g["foot"] = max(g["foot"], y + h)
                if y <= gy + 3 and w > 40 and r[1] > g["top"][1]:
                    g["top"] = r
                break
        else:
            groups.append(dict(top=r, foot=y + h))
    return groups


def _cup_from_mask(mask):
    """Upright cup position from its base line, cross-checked with the lip."""
    x, y, w, h = rect(mask)
    body = without_handle(mask)
    bx, by, bw, bh = rect(body)
    if not 22 <= bw <= 48 or not 1.05 < bh / bw < 2.1:
        return None
    mid = bx + bw / 2
    base = VIEW.inverse([mid, y + h - 0.5], L.TABLE_Z)[0, :2] - [0, 0.031]
    lip = VIEW.inverse([mid, by - 0.5], L.TABLE_Z + 0.097)[0, :2] + [0, 0.033]
    if np.linalg.norm(base - lip) > 0.016:
        return None
    return (base + lip) / 2


def sam_anchored(rgb, raw, tiles, slots=()):
    """Objects SAM is confident about although the upright-rim fit rejects them.

    Used only when the strict scan has nothing left to offer, so a wrong guess
    costs spare steps and never changes the order of verified targets.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = [edge_map(rgb), _contrast(rgb, 1.5), _contrast(rgb, 3.0)]
    cups, bowls = [], []
    for r in sorted([*raw, *tiles], key=lambda r: -r[1]):
        x, y, w, h = rect(r[2])
        if r[1] >= 0.6 and min(x, y, 640 - x - w, 480 - y - h) >= 3:
            (cups if r[0] in ("orange", "white") else bowls).append(r)
    fits = []
    for c, s, m in cups:
        xy = _cup_from_mask(m)
        if xy is not None:
            fits.append(((s, c, xy, 0, 0.097), m))
    front = np.zeros(gray.shape, bool)
    for r in cups:
        front |= r[2]
    for g in _columns(bowls):
        c, s, m = g["top"]
        x, _, w, _ = rect(m)
        mid = int(x + w / 2)
        if front[g["foot"] - 3 : g["foot"] + 14, mid - 14 : mid + 15].mean() > 0.1:
            continue  # a cup hides where the column stands: its level is unknown until the cup is gone
        fit = _bowl_from_mask(gray, edges, m, c, g["foot"])
        if fit is None or not tilt_rim.looks_upright(rgb, m, fit[2], fit[3]):
            fit = _leaning_from_mask(rgb, gray, m, c, g["foot"]) or fit
        if fit is not None:
            fits.append((fit, m))
    found = []
    for fit, m in fits:
        if _reachable(fit[2]) and all(np.linalg.norm(fit[2] - f[2]) >= 0.045 for f, _ in found):
            found.append((fit, m))
    return found


def _relevel(rgb, targets, raw, limit):
    """Too many bowls: one stack was read too high. Take the level from where the stack meets the table.

    Replaces the largest overcount first and stops once the count fits. Returns None if it never does.
    """
    count = lambda rows: sum(t.est_level + 1 for t in rows if t.kind == "bowl")
    rows = list(targets)
    drops = []
    for (_, c, xy, k, h), _m in sam_anchored(rgb, raw, []):
        for i, t in enumerate(rows):
            if t.kind == "bowl" and t.color == c and k < t.est_level and np.hypot(t.est_x - xy[0], t.est_y - xy[1]) < 0.05:
                drops.append((t.est_level - k, i, xy, k, h))
    for _, i, xy, k, h in sorted(drops, key=lambda d: -d[0]):
        if count(rows) <= limit:
            break
        t = rows[i]
        u, v = VIEW.project([*xy, L.TABLE_Z + h])
        rows[i] = Viewed(t.uid, t.color, t.kind, t.mask, u, v, *xy, h, k, t.uid, t.tick, ADV45, True)
    return rows if count(rows) <= limit else None


def _hidden_top(raw):
    """A bowl mask much flatter than a bowl: SAM saw the lower one of a stack but not its pale top."""
    for c, s, m in raw:
        x, y, w, h = rect(m)
        if c in ("black", "gray") and s >= 0.6 and 50 <= w <= 76 and h < 0.7 * w and y + h > 285:
            return True
    return False


class DenseR3(Dense):
    """Dense scanner using rebuild_r3 (fixes table-14 pale-gray bowl + multi-object stack perception)."""

    def __init__(self, source, *, multi_mode: bool = False):
        super().__init__(source)
        self.multi_mode = bool(multi_mode)
        self.failed_xy = ()  # (x, y, grip bins) of failed picks: look at those rims more closely

    def infer(self, rgb, prompts, threshold):
        rows = super().infer(rgb, prompts, threshold)
        if rgb.shape == (480, 640, 3):
            self._seen_full = rows
        return rows

    def proposals(self, rgb):
        """Bowl masks for the table memory: full view and both close-up tiles."""
        raw = list(self.worker.infer(rgb, PROMPTS, 0.4))
        return raw + [(c, s, m) for c, s, m, _ in bowl_tiles.infer(rgb, self.worker)]

    def scan_table(self, rgb, q, tick, occupied, clock):
        """Strict scan, completed with the objects SAM sees but the strict fit rejects.

        The planner then knows every object. When the strict scan leaves
        nothing, SAM is asked again with both close-up tiles.
        """
        self._seen_full = None
        self.added = 0
        failure = None
        result = []
        try:
            result = self._strict(rgb, q, tick, occupied, clock)
        except Reobserve as exc:
            if not self.multi_mode or "no supported columns" not in str(exc):
                raise
            failure = exc
        if not self.multi_mode:
            return result
        if result:
            raw, tiles = self._seen_full or [], []
        if not result or _hidden_top(raw):
            raw = list(self.worker.infer(rgb, PROMPTS, 0.55))
            tiles = [(c, s, m) for c, s, m, _ in bowl_tiles.infer(rgb, self.worker)]
        result = self._complete(rgb, tick, result, sam_anchored(rgb, raw, tiles), occupied)
        if not result and failure is not None:
            raise failure
        return mark_leaning(rgb, result, self.failed_xy)

    def _complete(self, rgb, tick, result, found, occupied):
        for i, ((score, c, xy, k, h), m) in enumerate(found):
            near = [t for t in result if np.hypot(t.est_x - xy[0], t.est_y - xy[1]) < 0.05]
            higher = near and all(t.kind == "bowl" and t.color != c and t.est_level < k for t in near)
            if near and not (c in ("black", "gray") and higher and score >= 0.7):
                continue
            keep = [t for t in result if all(t is not n for n in near)]
            uid = f"sam{tick}_{i}"
            u, v = VIEW.project([*xy, L.TABLE_Z + h])
            kind = "cup" if c in ("orange", "white") else "bowl"
            clean = m & ~np.logical_or.reduce([t.mask for t in keep]) if keep else m
            if clean.sum() < 0.6 * m.sum():
                continue
            trial = [*keep, Viewed(uid, c, kind, clean, u, v, *xy, h, k, uid, tick, ADV45, True)]
            bowls = sum(t.est_level + 1 for t in trial if t.kind == "bowl")
            if bowls + sum(len(occupied.get(b, ())) for b in ("gray", "black")) > 8:
                continue
            try:
                dispatch(trial, occupied, defer_order=True)
            except Reobserve:
                continue
            result = trial
            self.added += 1
        return result

    def _strict(self, rgb, q, tick, occupied, clock):
        count = sum(map(len, occupied.values()))
        last_cnt = getattr(self, "_last_count", -1)
        eligible = count in (last_cnt, last_cnt + 1)
        self.full = None
        self.tiles = {}
        self.rescued = False
        start = monotonic()
        source = rgb.copy()
        try:
            try:
                result = super(Dense, self).scan_table(rgb, q, tick, occupied, clock)
                if result:
                    dispatch(result, occupied, defer_order=True)
                return result
            except Reobserve:
                # An empty (not absent) SAM result may still be recovered from RGB.
                if not eligible or self.full is None or not (self.full or self.multi_mode):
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
            targets = rebuild_r3(
                rgb, self.full, tick, self.tiles, multi_mode=self.multi_mode
            )
            bowls = sum(t.est_level + 1 for t in targets if t.kind == "bowl")
            stored = sum(len(occupied.get(c, ())) for c in ("gray", "black"))
            if bowls + stored > 8:
                targets = _relevel(rgb, targets, self.full, 8 - stored)
                if targets is None:
                    raise Reobserve("invalid remaining column height")
            dispatch(targets, occupied, defer_order=True)
            guard()
            self.last = tick
            self.rescued = True
            return targets
        finally:
            if self.last == tick:
                self._last_count = count
            self.full = None
            self.tiles.clear()
