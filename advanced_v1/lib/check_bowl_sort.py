"""Offline bowl diagnostics from observed phase poses, independent of the DP order.

The collection quality check remains authoritative. This report is not a score.
"""

from collections import defaultdict
import json
import math
from pathlib import Path

from color16.layout import L, SLOTS


def colour(uid):
    return uid.split("_")[0]


def inspect(header, trace, final):
    sources = defaultdict(list)
    for name, (x, y, z, _) in header["source"].items():
        if colour(name) in ("black", "gray"):
            sources[(x, y)].append((z, name))
    columns = [[name for _, name in sorted(stack)] for stack in sources.values()]
    remaining = [stack.copy() for stack in columns]
    placed = defaultdict(list)
    issues, checks = [], []
    for row in trace:
        uid = row["uid"]
        c = colour(uid)
        if c not in ("black", "gray") or row["phase"] != 7:
            continue
        column = next((col for col in remaining if col and col[-1] == uid), None)
        if column is None:
            issues.append(f"{uid}: not exposed or duplicate")
            continue
        column.pop()
        prior = placed[c]
        slot = f"slot/{c}/0"
        support = prior[-1] if prior else slot
        if row["target"] != support:
            issues.append(f"{uid}: expected support {support}")
        pos = final[uid]
        xy = final[support][:2] if prior else SLOTS[slot]
        offset = math.dist(pos[:2], xy)
        dz = abs(pos[2] - (L.BASKET_FLOOR_Z + len(prior) * L.BOWL_STACK_STEP))
        nearest = min(
            ("black", "gray"), key=lambda k: math.dist(SLOTS[f"slot/{k}/0"], pos[:2])
        )
        if nearest != c:
            issues.append(f"{uid}: nearest slot belongs to {nearest}")
        if not (offset < 0.013 and dz < 0.015):
            issues.append(f"{uid}: placement out of tolerance")
        checks.append(
            dict(
                name=uid,
                support=support,
                nearest=nearest,
                xy_mm=round(offset * 1000, 3),
                height_error_mm=round(dz * 1000, 3),
            )
        )
        prior.append(uid)
    if any(remaining):
        issues.append("incomplete bowl releases")
    return dict(
        official=False,
        training_ready=False,
        source_bottom_to_top=columns,
        released_by_colour=dict(placed),
        checked=checks,
        issues=issues,
    )


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    result = inspect(
        json.loads((root / "initial.json").read_text()),
        [
            json.loads(line)
            for line in (root / "transitions.jsonl").read_text().splitlines()
        ],
        json.loads((root / "diagnostic.json").read_text())["final"],
    )
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
    print(result["released_by_colour"], result["issues"])
