"""Per-observation directed multigraph. Hidden layers never become pick objects."""

from dataclasses import replace
import numpy as np
from camera.adv45 import L, VIEW
from hybrid.vision import Reobserve
from refine.route import bits, arcs, blockers


def sectors(targets):
    # Snapshot-local only. Never cache RGB-derived geometry across observations.
    return [
        (
            bits(arcs(t)),
            {j: b for j, u in enumerate(targets) if i != j and (b := blockers(t, u))},
        )
        for i, t in enumerate(targets)
    ]


def build(targets, *, geometry=None):
    if (
        len({t.uid for t in targets}) != len(targets)
        or len({(t.profile, t.tick) for t in targets}) != 1
    ):
        raise Reobserve("mixed or duplicate graph observations")
    if geometry is None:
        geometry = sectors(targets)
    nodes = {}
    edges = []
    for t in targets:
        nodes[t.uid] = dict(
            kind=t.kind, color=t.color, layer=int(t.est_level) + 1, visible=True
        )
        previous = t.uid
        for level in reversed(range(t.est_level)):
            key = f"{t.uid}/under/{level}"
            if key in nodes:
                raise Reobserve("duplicate support")
            nodes[key] = dict(kind="bowl", color=None, layer=level + 1, visible=False)
            edges.append(dict(src=previous, dst=key, relation="above"))
            previous = key
    for target, (visible, limits) in zip(targets, geometry, strict=True):
        # Estimate unique relief. Several blockers may occupy the same sector.
        x, y = np.rint(
            VIEW.project([target.est_x, target.est_y + 0.038, L.TABLE_Z])
        ).astype(int)
        incoming = {}
        for j, other in enumerate(targets):
            if target.uid == other.uid:
                continue
            if target.kind == "bowl" and other.est_y > target.est_y:
                part = other.mask[y - 5 : y + 5, x - 15 : x + 16]
                if part.size and part.mean() > 0.05:
                    edges.append(
                        dict(
                            src=other.uid,
                            dst=target.uid,
                            relation="covers_base",
                            fraction=float(part.mean()),
                        )
                    )
            sector = limits.get(j, 0) & visible
            if not sector:
                continue
            # Removing a top bowl can leave another obstruction in place.
            remaining = 0
            if other.est_level:
                lower = replace(
                    other,
                    est_height=other.est_height - L.BOWL_STACK_STEP,
                    est_level=other.est_level - 1,
                )
                remaining = blockers(target, lower) & sector
            incoming[other.uid] = (sector, remaining)
        union = 0
        for sector, _ in incoming.values():
            union |= sector
        nodes[target.uid].update(
            available=(visible & ~union).bit_count(), supported=visible.bit_count()
        )
        for uid, (sector, remaining) in incoming.items():
            for other, (overlap, _) in incoming.items():
                if uid != other:
                    remaining |= overlap
            release = sector & ~remaining
            edges.append(
                dict(
                    src=uid,
                    dst=target.uid,
                    relation="blocks_angle",
                    sectors=[j for j in range(24) if sector >> j & 1],
                    opens=[j for j in range(24) if release >> j & 1],
                )
            )
    return dict(tick=int(targets[0].tick), nodes=nodes, edges=edges)


def discount(graph):
    # Only reward immediate gains. Recompute from RGB after every transfer.
    gain = {key: 0.0 for key, node in graph["nodes"].items() if node["visible"]}
    for e in graph["edges"]:
        if e["relation"] == "covers_base":
            gain[e["src"]] += 0.04 * e["fraction"]
        if e["relation"] == "blocks_angle" and e["opens"]:
            node = graph["nodes"][e["dst"]]
            gain[e["src"]] += 0.09 * len(e["opens"]) / node["supported"]
            if not node["available"]:
                gain[e["src"]] += 0.04
    return {key: min(0.06, g) for key, g in gain.items()}
