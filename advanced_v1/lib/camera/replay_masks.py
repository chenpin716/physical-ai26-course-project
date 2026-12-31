"""Replay saved SAM output without rendering, inference or robot actions."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import color16.closed_loop
from hybrid.columns import columns
from hybrid.control import Coordinator, assemble
from hybrid.motion import STEP, clear, scene_boxes
from hybrid.vision import Perception, Reobserve, dispatch
from . import BASE, ADV45
from .compare import pairs, COUNTS, stacks, make_robust_detector


def load_masks(path, detections):
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {f"mask_{i}" for i in range(len(detections))}:
            raise ValueError("mask manifest mismatch")
        return [
            (d["color"], d["score"], z[f"mask_{i}"]) for i, d in enumerate(detections)
        ]


def check_plan(front, q, targets, plan):
    prev = q
    steps = {}
    for leg in plan.legs:
        boxes = scene_boxes(targets, {}) if leg.name == "approach" else plan.boxes
        path = np.vstack((prev, leg.path))
        gap = float(np.abs(np.diff(path, axis=0)).max())
        if gap > STEP or not clear(path, boxes, leg.load):
            raise AssertionError(f"invalid path at {leg.name}, gap {gap}")
        prev = path[-1]
        steps[leg.name] = dict(samples=len(path) - 1, max_joint_step=gap)
    g = plan.pick
    target = next(t for t in targets if t.uid == g.cue.uid)
    info = dict(
        uid=target.uid,
        color=target.color,
        kind=target.kind,
        point=g.point,
        axis=g.axis,
        angle_deg=g.choice * 15,
        wrist_deg=float(np.degrees(plan.yaw)),
        legs=steps,
    )
    return info, g.render(front, 0, g.cue)


def bowl_probe(front, q, targets):
    ep = dispatch(targets, {})
    queue = list(ep.queue)
    reasons = {}
    for item in queue:
        if next(t.kind for t in targets if t.uid == item.uid) != "bowl":
            continue
        ep.queue = [item] + [other for other in queue if other != item]
        try:
            return (
                *check_plan(front, q, targets, assemble(ep, targets, {}, q, 0)),
                reasons,
            )
        except Reobserve as exc:
            reasons[item.uid] = str(exc)
    return None, front, reasons


def replay(images, q, detector, profile, matches, *, table_sensor=None):
    front = images["front"]
    row = dict(profile=profile, masks=len(matches), first=None, bowl=None)
    main = bowl = front
    sensor = table_sensor or Perception(
        SimpleNamespace(infer=lambda *a: matches), detector, 15, profile=profile
    )
    start = perf_counter()
    try:
        if table_sensor is None:
            targets = sensor.scan(front, 0, {}, lambda: 0)
        else:
            targets = sensor.scan_table(front, q, 0, {}, lambda: 0)
            row["masks"] = len(sensor.instances.tracks)
        row["scan_ms"] = round(1000 * (perf_counter() - start), 2)
        cols = columns(sensor.instances.tracks, elevated=profile == ADV45)
        row["tops"] = [
            dict(
                uid=t.uid,
                color=t.color,
                layers=cols.get(t.uid, (None, 1))[1],
                estimated=int(t.est_level + 1),
                pickable=bool(t.pickable),
            )
            for t in targets
        ]
        try:
            h, row["blocked"] = Coordinator().reserve(targets, q, 0, lambda: None)
            row["plan_ms"] = round(1000 * (perf_counter() - start) - row["scan_ms"], 2)
            row["first"], main = check_plan(front, q, targets, h.plan)
        except Reobserve as exc:
            row["reject"] = str(exc)
            row["plan_ms"] = round(1000 * (perf_counter() - start) - row["scan_ms"], 2)
        row["bowl"], bowl, row["bowl_deferred"] = bowl_probe(front, q, targets)
    except Reobserve as exc:
        row.setdefault("scan_ms", round(1000 * (perf_counter() - start), 2))
        row["reject"] = str(exc)
    return row, main, bowl


def tile(n, row, front, marked, key):
    choice = row[key]
    label = "Original" if row["profile"] == BASE else "45 deg"
    title = f"{label}   |   {n} items   |   "
    if choice:
        title += f"{choice['color']} {choice['kind']}   {choice['angle_deg']} deg"
    else:
        title += "DEFER"
    if key == "bowl" and choice:
        x, y = np.clip(np.rint(choice["point"]).astype(int), [80, 60], [560, 420])
        body = np.hstack(
            [
                cv2.resize(
                    img[y - 60 : y + 60, x - 80 : x + 80],
                    (320, 240),
                    interpolation=cv2.INTER_NEAREST,
                )
                for img in (front, marked)
            ]
        )
    else:
        body = marked[164:404]
    bar = np.full((36, 640, 3), (16, 32, 48), np.uint8)
    cv2.putText(
        bar,
        title,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (176, 237, 221),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([bar, body])


def run(root, masks, out, detector, seed):
    source = json.loads((masks / "review.json").read_text())
    if (
        source["source"] != "SAM 3.1"
        or source["seed"] != seed
        or source["training_ready"] is not False
        or len(source["scenes"]) != len(COUNTS)
    ):
        raise ValueError("wrong source or seed")
    inputs = pairs(root, seed)
    out.mkdir(exist_ok=False)
    rows = []
    panels = {"first": [], "bowl": []}
    for i, (scene, pair) in enumerate(zip(source["scenes"], inputs, strict=True)):
        if tuple(scene["counts"]) != COUNTS[i] or scene["stacks"] != stacks(i):
            raise ValueError("reset mismatch")
        for profile, view, (images, q) in zip(
            (BASE, ADV45), scene["views"], pair, strict=True
        ):
            if view["profile"] != profile:
                raise ValueError("camera mismatch")
            matches = load_masks(
                masks / f"{i}_{profile}" / "instances.npz", view["detections"]
            )
            row, main, bowl = replay(images, q, detector, profile, matches)
            row.update(
                items=sum(COUNTS[i]),
                original_guide=bool(view["guide"]),
                saved_sam_ms=view["sam_ms"],
            )
            for key, marked in (("first", main), ("bowl", bowl)):
                panels[key].append(
                    tile(row["items"], row, images["front"], marked, key)
                )
            rows.append(row)
    for key, tiles in panels.items():
        Image.fromarray(
            np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)])
        ).save(out / f"{key}.png")
    (out / "replay.json").write_text(
        json.dumps(
            dict(seed=seed, training_ready=False, rows=rows), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "masks", "out"):
        parser.add_argument("--" + key, required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    os.chdir(Path(color16.closed_loop.__file__).parents[1])
    run(**vars(args), detector=make_robust_detector())
