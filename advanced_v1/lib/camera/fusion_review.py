"""Frozen Adv45 open-gripper audit. No contact, labels or control feedback."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from . import ADV45
from .feedback import report
from .shadow import audit, check
from .sweep import PHASES
from .replay_masks import replay
from hybrid.vision import Perception


class Recorder:
    def __init__(self, worker):
        self.worker = worker
        self.calls = []
        self.masks = {}

    def infer(self, rgb, prompts, threshold):
        start = perf_counter()
        result = list(self.worker.infer(rgb, prompts, threshold))
        elapsed = round((perf_counter() - start) * 1000, 2)
        names = []
        for i, (color, score, mask) in enumerate(result):
            key = f"call{len(self.calls)}_{i}"
            self.masks[key] = mask.copy()
            names.append(dict(color=color, score=float(score), mask=key))
        self.calls.append(dict(shape=rgb.shape, ms=elapsed, detections=names))
        return result


def observe(worker, front, q):
    recorder = Recorder(worker)
    sensor = Perception(recorder, None, 4, profile=ADV45)
    plan, main, bowl = replay(
        dict(front=front), q, None, ADV45, [], table_sensor=sensor
    )
    seen = []
    if sensor.instances is not None:
        for t in sensor.instances.tracks.values():
            seen.append((t.color, 1.0, t.mask))
            recorder.masks[f"seen_{len(seen) - 1}"] = t.mask
    row = dict(calls=recorder.calls, plan=plan, colors=[t[0] for t in seen])
    return row, seen, recorder.masks, main, bowl


def review(root, worker, *, source):
    meta = check(root)
    if meta["revision"] != 3:
        raise ValueError("expected new validation seeds")
    out = root / "audit"
    out.mkdir()
    summary = dict(
        source=source, training_ready=False, scenes=[], feedback=report(root)
    )
    panels = []
    for i, scene in enumerate(meta["scenes"]):
        base = root / "sweep" / str(i)
        joints = np.array(json.loads((base / "joints.json").read_text()))
        rows = []
        tiles = []
        for phase, tick in zip(PHASES, meta["ticks"], strict=True):
            with Image.open(base / f"{tick}_front.png") as image:
                front = np.asarray(image)
            row, seen, masks, main, bowl = observe(
                worker, front, joints[tick - meta["ticks"][0]]
            )
            row.update(phase=phase, tick=tick)
            plan = row["plan"]
            stem = f"{i}_{phase}"
            if phase in ("before", "after"):
                np.savez_compressed(out / f"{stem}.npz", **masks)
                for key, rendered in (("first", main), ("bowl", bowl)):
                    if plan[key]:
                        Image.fromarray(rendered).save(out / f"{stem}_{key}.png")
                if phase == "before":
                    anchor, reference = front, seen
                else:
                    row["association"] = audit(anchor, front, reference, seen)
                status = (
                    f"{len(seen)} masks / {len(row['calls'])} calls"
                    if plan["first"]
                    else "HOLD"
                )
            else:
                if row["calls"] or plan.get("reject") != "arm overlaps source view":
                    raise ValueError("arm veto failed")
                status = "arm blocked"
            rows.append(row)
            view = cv2.resize(
                main[150:390, 80:560], (320, 160), interpolation=cv2.INTER_AREA
            )
            bar = np.full((28, 320, 3), (15, 34, 49), np.uint8)
            cv2.putText(
                bar,
                f"{i + 1} {phase}   {status}",
                (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.47,
                (213, 250, 246),
                1,
                cv2.LINE_AA,
            )
            tiles.append(np.vstack((bar, view)))
        panels.append(np.hstack(tiles))
        summary["scenes"].append(dict(**scene, views=rows))
        (out / f"{i}.json").write_text(
            json.dumps(summary["scenes"][-1], indent=2, allow_nan=False)
        )
        print(i, scene["seed"], [len(v["calls"]) for v in rows], flush=True)
    Image.fromarray(np.vstack(panels)).save(out / "comparison.png")
    (out / "review.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    from foodcourt_v2.sam31_worker import Sam31Process

    p = argparse.ArgumentParser()
    for opt in ("root", "checkpoint", "python"):
        p.add_argument("--" + opt, type=Path, required=True)
    args = p.parse_args()
    if os.environ.get("EXPCTL_STAGE") != "sam31-shadow":
        p.error("requires expctl")
    with closing(Sam31Process(args.python, args.checkpoint)) as worker:
        review(args.root, worker, source="SAM 3.1")
