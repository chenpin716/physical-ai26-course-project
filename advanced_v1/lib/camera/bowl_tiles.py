"""Read-only SAM 3.1 diagnostic on saved RGB. No simulation, policy or labels."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image


PROMPTS = (("bowl", "bowl"), ("black", "black bowl"), ("gray", "gray bowl"))
WINDOWS = ((0, 160, 384, 416), (256, 160, 640, 416))


def infer(front, worker, *, guard=None):
    if front.shape != (480, 640, 3) or front.dtype != np.uint8:
        raise ValueError("expected native RGB")
    found = []
    for x, y, right, bottom in WINDOWS:
        if guard is not None:
            guard()
        crop = front[y:bottom, x:right].copy()
        for c, s, m in worker.infer(crop, PROMPTS, 0.55):
            if (
                c not in dict(PROMPTS)
                or not 0.55 <= s <= 1
                or m.shape != crop.shape[:2]
                or m.dtype != bool
                or not m.any()
            ):
                raise ValueError("malformed tile response")
            yy, xx = np.nonzero(m)
            if (
                xx.min() < 3
                or xx.max() >= right - x - 3
                or yy.min() < 3
                or yy.max() >= bottom - y - 3
            ):
                continue
            # The central overlap gives either side a full view of a rim.
            # Keep both hypotheses near the seam for explicit ambiguity tests.
            center = x + (int(xx.min()) + int(xx.max())) / 2
            if (x == 0 and center > 336) or (x > 0 and center < 304):
                continue
            mask = np.zeros(front.shape[:2], bool)
            mask[y:bottom, x:right] = m
            found.append((c, float(s), mask, x))
        if not np.array_equal(front[y:bottom, x:right], crop):
            raise ValueError("worker modified tile")
    return found


def selected(root):
    from .shadow import check

    meta = check(root)
    if meta.get("revision") != 2:
        raise ValueError("unexpected camera sweep")
    for i in range(len(meta["scenes"])):
        for idx, phase in ((0, "before"), (-1, "after")):
            tick = meta["ticks"][idx]
            yield i, phase, root / "sweep" / str(i) / f"{tick}_front.png"


def collect(inputs, out, worker, *, source):
    out.mkdir(exist_ok=False)
    rows = []
    for i, phase, path in inputs:
        with Image.open(path) as im:
            front = np.array(im)
        start = perf_counter()
        found = infer(front, worker)
        elapsed = round(1000 * (perf_counter() - start), 2)
        name = f"{i}_{phase}"
        row = dict(
            frame=name,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            ms=elapsed,
            detections=[dict(color=c, score=s, x=x) for c, s, m, x in found],
        )
        np.savez_compressed(
            out / f"{name}.npz",
            **{f"mask_{j}": m for j, (_, _, m, _) in enumerate(found)},
        )
        (out / f"{name}.json").write_text(json.dumps(row, allow_nan=False))
        print(name, len(found), elapsed, flush=True)
        rows.append(row)
    (out / "tiles.json").write_text(
        json.dumps(
            dict(source=source, windows=WINDOWS, training_ready=False, rows=rows),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    from foodcourt_v2.sam31_worker import Sam31Process

    parser = argparse.ArgumentParser()
    for key in ("root", "out", "checkpoint", "python"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("EXPCTL_STAGE") != "sam31-shadow":
        parser.error("dedicated SAM diagnostics only")
    inputs = list(selected(args.root))
    if args.out.exists() or len(inputs) != 16:
        raise ValueError("invalid diagnostic destination or inputs")
    with closing(Sam31Process(args.python, args.checkpoint)) as worker:
        collect(inputs, args.out, worker, source="SAM 3.1")
