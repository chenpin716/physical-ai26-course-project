"""Execute only the first certified transfer of a directed route."""

from collections import Counter
from hybrid.vision import Reobserve
from hybrid.motion import fk, Blocked
from hybrid.control import assemble
from refine.route import arcs
from .guard import restrictions
from .network import prepare, Network


def align(ep, columns, trace):
    items = {o.uid: o for o in ep.queue}
    ep.queue = [items[p["uid"]] for p in trace["path"]]
    for c, cols in columns.items():
        offset = len(ep.placed.get(c, []))
        selected = tuple(
            int(p["slot"].split("/")[-1])
            for p in trace["path"]
            if items[p["uid"]].color == c
        )
        if set(selected) != set(cols[offset : offset + len(selected)]) or len(
            set(selected)
        ) != len(selected):
            raise Reobserve("unexpected slot assignment")
        ep.cup_columns[c] = cols[:offset] + selected + cols[offset + len(selected) :]
    ep.white_slots = ep.cup_columns["white"]
    if ep.cue().slot != trace["path"][0]["slot"]:
        raise Reobserve("slot cue mismatch")


def certify(ep, solution, q, tick, slots, retry=None):
    g = solution.g
    columns = dict(ep.cup_columns)
    blocked = []
    unlock = Counter()

    # Try nonblocking moves in DP order before any last-resort reservation breach.
    def conflicts(first):
        return g.reserve[-1, first[2]] > 0

    for first in sorted(solution.first, key=conflicts):
        _, i, j = first
        target = g.targets[i]
        if retry and target.uid != retry[0]:
            continue
        trace = solution.trace(first)
        align(ep, columns, trace)
        visible = arcs(target)
        excluded = [retry[1]] if retry else []
        guards = restrictions(target)
        try:
            if not visible:
                raise Reobserve("no visible rim")
            for _ in range(2):
                for mask in guards or [[]]:
                    try:
                        plan = assemble(
                            ep,
                            g.targets,
                            slots,
                            q,
                            tick,
                            compact=True,
                            unlock=unlock,
                            excluded=excluded + mask,
                        )
                        break
                    except (Reobserve, Blocked):
                        if not guards or mask == guards[-1]:
                            raise
                if plan.place.slot != g.keys[j] or plan.place.uid != target.uid:
                    raise Reobserve("uncertified slot identity")
                if plan.pick.choice in visible:
                    return (
                        ep,
                        plan,
                        dict(
                            route=trace,
                            guarded=bool(guards),
                            reserved=[
                                key
                                for k, key in enumerate(g.keys)
                                if g.reserve[-1, k] > 0
                            ],
                            fallback=bool(conflicts(first)),
                            blocked=blocked,
                            chosen=target.uid,
                            slot=g.keys[j],
                            excluded=excluded,
                            states=len(g.m),
                            pairs=len(solution.first),
                        ),
                    )
                excluded.append(int(plan.pick.choice))
            raise Reobserve("no common grip sector")
        except (Reobserve, Blocked) as exc:
            blocked.append((target.uid, g.keys[j], str(exc)))
    raise Reobserve("no checked transfer " + str(blocked))


def choose(targets, q, tick, placed, slots, retry=None):
    ep = prepare(targets, placed, slots)
    g = Network(ep, targets, fk(q)[0][0, -1, :2])
    return certify(ep, g.solve(), q, tick, slots, retry)
