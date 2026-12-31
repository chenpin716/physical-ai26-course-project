"""Bind the current tracker observation and DP selection to an RGB frame."""

import base64
import numpy as np
from hybrid.records import encode, decode
from tuning.cues import OnlineGuide


def pack(g, choice, slot, mode):
    row = encode(g)
    return dict(
        row,
        mask=base64.b64encode(row["mask"]).decode("ascii"),
        choice=int(choice),
        slot=slot,
        mode=mode,
    )


def validate(row, tick, command, front, prompted):
    g = decode(dict(row, mask=base64.b64decode(row["mask"], validate=True)))
    if (
        g.tick + 60 != tick
        or g.cue.text != command
        or g.cue.slot != row["slot"]
        or (
            g.choice is not None
            and (g.choice != row["choice"] or g.choice not in g.arcs)
        )
        or (g.choice is None) != (row["mode"] != "source")
        or not g.mask.any()
    ):
        raise ValueError("stale or mismatched guide")
    expected = OnlineGuide.from_current(g).render(front, g.tick, g.cue)
    if not np.array_equal(expected, prompted):
        raise ValueError("inconsistent prompt")
