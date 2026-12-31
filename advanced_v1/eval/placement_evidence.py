"""Shadow-only RGB placement checks. No task labels, rendered IDs, or physical object poses."""

from math import dist
from types import SimpleNamespace

import numpy as np
from camera.table_checks import slot_evidence

# Same physical association radius as camera.table_checks.verify_removal.
MATCH_M = 0.024
BOWLS = {"black", "gray"}


def source_change(target, before, after):
    """Compare exposed columns, not IDs. A newly exposed bowl can change color."""
    if after is None or sum(t == target for t in before) != 1:
        return "unknown"

    def at(objects, reference):
        return [t for t in objects if dist(t["xy"], reference["xy"]) < MATCH_M]

    if len(at(before, target)) != 1:
        return "ambiguous"
    remaining = list(after)
    for t in before:
        if t == target:
            continue
        near = at(remaining, t)
        if len(near) != 1 or len(at(before, near[0])) != 1:
            return "ambiguous"
        other = near[0]
        if (other["color"], other["source_level"]) != (t["color"], t["source_level"]):
            return "other_changed"
        remaining.remove(other)

    level = target["source_level"]
    if not remaining:
        return "removed" if level == 0 else "column_missing"
    if len(remaining) != 1 or not at(remaining, target):
        return "ambiguous"
    now = remaining[0]
    if now["source_level"] == level and now["color"] == target["color"]:
        return "unchanged"
    if (
        level > 0
        and now["source_level"] == level - 1
        and target["color"] in BOWLS
        and now["color"] in BOWLS
    ):
        return "removed"
    return "ambiguous"


def review_placement(meta, slot, before, previous, current):
    """Assess source disappearance and slot color, change, and motion independently."""
    target = meta["target"]
    if slot.split("/")[1] != target["color"]:
        raise ValueError("slot does not match the selected category")
    change = source_change(target, meta["scene"], meta.get("after"))
    result = {"source": change, "verdict": "inconclusive"}
    if previous is None:
        return result
    for rgb in (before, previous, current):
        if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
            raise ValueError("expected unmodified front RGB")
    cue = SimpleNamespace(slot=slot, level=meta["destination_level"])
    evidence = slot_evidence(before, previous, current, cue)
    result.update(evidence)
    if change == "removed" and evidence["stable"]:
        result["verdict"] = "supported"
    elif change == "unchanged" and not evidence["stable"]:
        result["verdict"] = "source_remains"
    return result


class SlotWatch:
    """Read-only deferred confirmation at distinct, already available camera scans.

    Uses no extra simulation steps. Retire an observation before its slot can be
    filled again, including on a failed attempt that could have dropped a load.
    """

    def __init__(self):
        self.pending = {}

    def reserve(self, slot):
        self.pending.pop(slot, None)

    def watch(self, transfer, tick, meta, slot, before, previous, current):
        self.reserve(slot)
        initial = review_placement(meta, slot, before, previous, current)
        if initial["source"] == "removed" and initial["verdict"] == "inconclusive":
            self.pending[slot] = (transfer, tick, meta, before.copy(), current.copy())
        return initial

    def rescan(self, tick, front):
        results = []
        for slot, (transfer, last_tick, meta, before, previous) in list(self.pending.items()):
            if tick < last_tick:
                raise ValueError("non-monotone rescan")
            if tick == last_tick:
                continue
            ev = review_placement(meta, slot, before, previous, front)
            results.append((transfer, tick, ev))
            if ev["verdict"] == "supported":
                self.reserve(slot)
            else:
                self.pending[slot] = (transfer, tick, meta, before, front.copy())
        return results
