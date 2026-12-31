"""CPU candidate for a continuous Adv45 transfer. No simulator import."""

import numpy as np
from hybrid.motion import STEP, clear
from hybrid.vision import Reobserve

# Reference speed in radians per frame, minimum travel, compulsory dwell.
PROFILE = {
    "approach": (0.015, 10, 0),
    "align": (0.0105, 18, 5),
    "close": (0, 0, 14),
    "lift": (0.012, 20, 0),
    "carry": (0.015, 16, 0),
    "lower": (0.0115, 21, 5),
    "release": (0, 0, 11),
    "retreat": (0.014, 17, 9),
    "home": (0.014, 12, 10),
}
CHAIN = {"approach": "align", "lift": "carry", "carry": "lower"}


def segment(start, leg, *, incoming=False, outgoing=False):
    speed, minimum, hold = PROFILE[leg.name]
    path = np.vstack([start, leg.path])
    if path.shape[1] != 7 or not np.isfinite(path).all():
        raise ValueError("invalid motion")
    distance = np.r_[0, abs(np.diff(path, axis=0)).max(1).cumsum()]
    tail = np.repeat(path[-1:], hold, axis=0)
    if distance[-1] < 1e-8:
        return np.repeat(path[-1:], max(1, hold), axis=0)
    if not speed:
        raise ValueError("motion during grip transition")
    # Taper to the mid-point between headings. No stationary frame between
    # approach and alignment or along the ascent to the release corridor.
    left, right = (4 if incoming else 7), (4 if outgoing else 7)
    if leg.name == "approach" and outgoing:
        # Let the shoulder brake before the near-vertical descent.
        right = 12
    n = max(minimum, int(np.ceil(distance[-1] / speed + (left + right) / 2)))
    u = np.arange(n) + 0.5
    v = np.minimum(1, np.minimum(u / left, (n - u) / right))
    d = distance[-1] * v.cumsum() / v.sum()
    moving = np.column_stack([np.interp(d, distance, col) for col in path.T])
    return np.vstack([moving, tail])


def schedule(start, legs, boxes):
    prev = None
    for i, leg in enumerate(legs):
        incoming = prev is not None and CHAIN.get(prev) == leg.name
        outgoing = i + 1 < len(legs) and CHAIN.get(leg.name) == legs[i + 1].name
        samples = segment(start, leg, incoming=incoming, outgoing=outgoing)
        # Cups can transition from a stable pinch before the bowl dwell.
        # The runner still requires four measured frames and a checked ascent.
        if (
            leg.name == "close"
            and i + 1 < len(legs)
            and legs[i + 1].name == "lift"
            and legs[i + 1].load is not None
            and legs[i + 1].load.cup
        ):
            samples = samples[:10]
        if leg.name == "lift" and leg.load is not None and leg.load.cup:
            # A diagonal departure can put the first rising knot just past
            # the handoff velocity bound. Densify only the entry interval.
            delta = abs(np.diff(np.vstack([start, samples]), axis=0)).max(1)
            distance = np.r_[0, abs(samples[:-1] - start).max(1)]
            split = np.flatnonzero((distance < 0.015) & (delta > 0.004))
            if len(split):
                before = np.vstack([start, samples[:-1]])[split]
                samples = np.insert(
                    samples, split, (before + samples[split]) / 2, axis=0
                )
        checked = boxes[i]
        if leg.name == "carry" and leg.load is not None and leg.load.compact:
            from .compact import carry_reserve

            checked = carry_reserve(checked)
        elif (
            leg.name == "lower"
            and leg.load is not None
            and leg.load.compact
            and not leg.load.cup
        ):
            from .compact import basket_reserve

            checked = basket_reserve(checked)
        path = np.vstack([start, samples])
        if abs(np.diff(path, axis=0)).max() > STEP / 2 + 1e-7 or not clear(
            path, checked, leg.load
        ):
            # Arc-length resampling can cut a corner at a detour. In that
            # case retain every original knot and subdivide in place.
            original = np.vstack([start, leg.path])
            div = np.maximum(
                1,
                np.ceil(abs(np.diff(original, axis=0)).max(1) / (STEP / 2)).astype(int),
            )
            parts = [
                np.linspace(u, v, n + 1)[1:]
                for u, v, n in zip(original[:-1], original[1:], div, strict=True)
            ]
            samples = np.vstack(
                [*parts, np.repeat(original[-1:], PROFILE[leg.name][2], axis=0)]
            )
            if not clear(np.vstack([start, samples]), checked, leg.load):
                raise Reobserve("uncertified retime " + leg.name)
        yield leg, boxes[i], samples
        prev = leg.name
        start = samples[-1]
