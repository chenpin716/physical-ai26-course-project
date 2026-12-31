"""Read-only paired front-camera diagnostics. Never authorizes collection."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from color16.closed_loop import _CAM_Q, make_robust_detector
from color16.layout import L
from hybrid.control import Coordinator
from hybrid.vision import Perception, Reobserve
from . import ADV45, BASE
from .adv45 import VIEW
from .preview import COUNTS, stacks


def read_view(root, profile, seed):
    folder = root / profile
    meta = json.loads((folder / "camera.json").read_text())
    pos, rot = (
        (L.FRONT_POSITION, _CAM_Q)
        if profile == BASE
        else (VIEW.position, VIEW.quaternion)
    )
    if not (
        meta["profile"] == profile
        and meta["seed"] == seed
        and meta["training_ready"] is False
        and meta["convention"] == "opengl"
        and np.shape(meta["position"]) == (3,)
        and np.shape(meta["rotation"]) == (4,)
        and np.allclose(meta["position"], pos, atol=1e-5, rtol=0)
        and np.allclose(meta["rotation"], rot, atol=1e-5, rtol=0)
        and len(meta["scenes"]) == len(COUNTS)
    ):
        raise ValueError("preview calibration or seed mismatch")
    result = []
    for i, row in enumerate(meta["scenes"]):
        q = np.asarray(row["joints"], float)
        if (
            tuple(row["counts"]) != COUNTS[i]
            or row["stacks"] != stacks(i)
            or q.shape != (7,)
            or not np.isfinite(q).all()
        ):
            raise ValueError("unexpected reset or arm state")
        images = {}
        for key in ("front", "wrist"):
            with Image.open(folder / f"{i}_{key}.png") as image:
                if (
                    image.mode != "RGB"
                    or image.size != (640, 480)
                    or image.format != "PNG"
                ):
                    raise ValueError("expected native RGB PNG")
                images[key] = np.array(image)
        result.append((images, q))
    return result


def pairs(root, seed):
    views = [read_view(root, p, seed) for p in (BASE, ADV45)]
    for (a, qa), (b, qb) in zip(*views):
        if np.array_equal(a["front"], b["front"]):
            raise ValueError("identical front frames")
        if not np.allclose(qa, qb, atol=1e-4, rtol=0):
            raise ValueError("arm state differs between renders")
    return list(zip(*views))


class Timed:
    def __init__(self, worker):
        self.worker = worker
        self.matches = []
        self.ms = None

    def infer(self, *args):
        start = perf_counter()
        self.matches = list(self.worker.infer(*args))
        self.ms = round((perf_counter() - start) * 1000, 2)
        return self.matches


def inspect(front, q, profile, worker, detector, folder):
    timer = Timed(worker)
    # Static frames only. Production latency needs an independent measured limit.
    sensor = Perception(timer, detector, 15, profile=profile)
    row = dict(profile=profile, visible=None, guide=None)
    marked = front.copy()
    start = perf_counter()
    try:
        targets = sensor.scan(front, 0, {}, lambda: 0)
        row["visible"] = [
            dict(id=t.uid, color=t.color, level=int(t.est_level)) for t in targets
        ]
        if not targets:
            raise Reobserve("no RGB-confirmed target")
        active, blocked = Coordinator().reserve(targets, q, 0, lambda: None)
        g = active.plan.pick
        row.update(
            guide=dict(
                id=g.cue.uid,
                point=g.point,
                axis=g.axis,
                angle_deg=g.choice * 15,
                feasible_arcs=g.arcs,
            ),
            deferred=blocked,
        )
        marked = g.render(front, 0, g.cue)
    except Reobserve as exc:
        row["reject"] = str(exc)
    row.update(
        sam_ms=timer.ms,
        pipeline_ms=round((perf_counter() - start) * 1000, 2),
        detections=[dict(color=c, score=float(s)) for c, s, _ in timer.matches],
    )
    folder.mkdir()
    np.savez_compressed(
        folder / "instances.npz",
        **{f"mask_{j}": m for j, (_, _, m) in enumerate(timer.matches)},
    )
    Image.fromarray(marked).save(folder / "guide.png")
    # A failed frame still gets a review crop. It never receives a fabricated guide.
    center = (row["guide"] or {}).get("point", (320, 240))
    x, y = np.clip(np.rint(center).astype(int), [80, 60], [560, 420])
    crops = [
        cv2.resize(
            img[y - 60 : y + 60, x - 80 : x + 80],
            (320, 240),
            interpolation=cv2.INTER_NEAREST,
        )
        for img in (front, marked)
    ]
    title = np.full((34, 640, 3), (25, 34, 46), np.uint8)
    info = f"{profile}   masks {len(timer.matches)}   "
    info += f"axis {g.choice * 15} deg" if row["guide"] else "DEFER"
    cv2.putText(
        title,
        info,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (238, 243, 251),
        1,
        cv2.LINE_AA,
    )
    return row, np.vstack((title, np.hstack(crops)))


def compare(inputs, out, worker, detector, *, seed, source):
    out.mkdir(exist_ok=False)
    report = dict(source=source, seed=seed, training_ready=False, scenes=[])
    panels = []
    for i, pair in enumerate(inputs):
        wrist = [a["wrist"] for a, _ in pair]
        scene = dict(
            counts=COUNTS[i],
            stacks=stacks(i),
            wrist_identical=np.array_equal(*wrist),
            wrist_mae=float(cv2.absdiff(*wrist).mean()),
            views=[],
        )
        tiles = []
        for profile, (images, q) in zip((BASE, ADV45), pair):
            row, tile = inspect(
                images["front"], q, profile, worker, detector, out / f"{i}_{profile}"
            )
            scene["views"].append(row)
            tiles.append(tile)
        panels.append(np.hstack(tiles))
        report["scenes"].append(scene)
    bar = np.full((42, 1280, 3), (14, 26, 43), np.uint8)
    cv2.putText(
        bar,
        f"{source}   |   2x RGB / guide per view   |   static review only",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (122, 226, 212),
        2,
        cv2.LINE_AA,
    )
    Image.fromarray(np.vstack([bar, *panels])).save(out / "comparison.png")
    (out / "review.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    from contextlib import closing
    from foodcourt_v2.sam31_worker import Sam31Process

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if os.environ.get("EXPCTL_STAGE") != "sam31-review":
        parser.error("SAM review requires its own expctl stage")
    inputs = pairs(args.root, args.seed)
    out = args.out or args.root / "diagnostic"
    if out.exists():
        raise FileExistsError(out)
    detector = make_robust_detector()
    with closing(Sam31Process(args.python, args.checkpoint)) as worker:
        compare(
            inputs,
            out,
            worker,
            detector,
            seed=args.seed,
            source="SAM 3.1",
        )
