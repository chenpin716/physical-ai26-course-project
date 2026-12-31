"""Graph DP over visible targets with a certified RGB rim and destination."""

from dataclasses import replace
import numpy as np
from hybrid.control import assemble
from hybrid.vision import Reobserve
from .plan import choose as route


def selected(targets, plan, decision):
    matches = [t for t in targets if t.uid == decision["chosen"]]
    if len(matches) != 1 or matches[0].uid != plan.place.uid or not matches[0].pickable:
        raise Reobserve("ambiguous RGB reservation")
    return matches[0]


def choose(targets, q, tick, placed, slots, retry=None):
    if retry is not None:
        raise Reobserve("no retries")
    ep, plan, decision = route(targets, q, tick, placed, slots)
    selected(targets, plan, decision)
    decision["candidates"] = [dict(choice=int(plan.pick.choice))]
    return ep, plan, decision


def teacher_plan(ep, targets, slots, q, tick, plan, xy):
    (target,) = (t for t in targets if t.uid == plan.place.uid)
    xy = np.asarray(xy, dtype=float)
    if (
        xy.shape != (2,)
        or not np.isfinite(xy).all()
        or np.linalg.norm(xy - [target.est_x, target.est_y]) > 0.010
    ):
        raise Reobserve("teacher and RGB identity disagree")
    calibrated = replace(target, est_x=float(xy[0]), est_y=float(xy[1]))
    scene = [calibrated if t is target else t for t in targets]
    k = plan.pick.choice
    excluded = [(k + d) % 24 for d in range(2, 23)]
    revised = assemble(ep, scene, slots, q, tick, compact=True, excluded=excluded)
    if revised.pick.choice != k or revised.place != plan.place:
        raise Reobserve("calibration changed RGB reservation")
    return revised
