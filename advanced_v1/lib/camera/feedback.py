"""CPU diagnostics for a simulated empty-hand sweep, using logged joints only."""

import json
from pathlib import Path
import numpy as np
from hybrid.motion import Box, STEP, clear, envelope, scene_boxes
from .sweep import trajectory


def measure(q, commands, ticks, fingers=None):
    q = np.asarray(q)
    command = np.asarray(commands)[ticks[0] :]
    if q.shape != command.shape or not np.isfinite(q).all():
        raise ValueError("invalid arm log")
    p, r, _ = envelope(q)
    z = (p[:, 28:, 2] - r[28:]).min(1)
    idx = np.asarray(ticks) - ticks[0]
    delta = abs(q[idx] - command[idx]).max(1)
    step = float(abs(np.diff(q, axis=0)).max())
    boxes = [*scene_boxes([], {}), Box((7, 3, 0.79), (0.55, 0.15, 0.10), "tableware")]
    result = dict(
        clear=bool(clear(q, boxes)),
        min_z=float(z.min()),
        min_tick=int(z.argmin() + ticks[0]),
        max_step=step,
        within_step=step <= STEP,
        errors=delta.tolist(),
        settled=bool(delta.max() <= 0.045),
    )
    if fingers is not None:
        fingers = np.asarray(fingers)
        if fingers.shape != (len(q), 2) or not np.isfinite(fingers).all():
            raise ValueError("invalid finger log")
        width = fingers.sum(1)
        result.update(min_open=float(width.min()), max_open=float(width.max()))
    return result


def report(root):
    root = Path(root)
    meta = json.loads((root / "sweep/camera.json").read_text())
    revision = meta.get("revision", 1)
    path = trajectory(revision)
    if meta["ticks"] != path["ticks"]:
        raise ValueError("wrong trajectory")
    rows = []
    for i, _ in enumerate(meta["scenes"]):
        folder = root / "sweep" / str(i)
        q = json.loads((folder / "joints.json").read_text())
        fingers = (
            json.loads((folder / "fingers.json").read_text()) if revision >= 2 else None
        )
        rows.append(measure(q, path["q"], path["ticks"], fingers))
    return rows


if __name__ == "__main__":
    import sys

    print(json.dumps(report(sys.argv[1]), indent=2, allow_nan=False))
