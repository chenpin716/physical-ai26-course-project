"""Offline visibility audit on a stationary table. No control or cached guide reuse."""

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
from .adv45 import VIEW, bowl_consensus, check_arm
from .sweep import PHASES, trials, trajectory
from .replay_masks import replay
from hybrid.vision import PROMPTS, Perception, Reobserve
from types import SimpleNamespace


def audit(anchor, front, reference, matches):
    """One-to-one appearance check for an open gripper pass over stationary objects."""
    change = np.max(cv2.absdiff(anchor, front), axis=2) > 30
    pairs = []
    fractions = []
    for c, _, m in reference:
        fractions.append(float(change[m].mean()))
        ids = []
        for j, (k, _, other) in enumerate(matches):
            if c == k and (m & other).sum() > 0.65 * (m | other).sum():
                ids.append(j)
        pairs.append(ids)
    flat = [j for ids in pairs for j in ids]
    results = []
    for i, (ids, frac) in enumerate(zip(pairs, fractions, strict=True)):
        unique = len(ids) == 1 and flat.count(ids[0]) == 1
        results.append(
            dict(
                index=i,
                changed=round(frac, 4),
                occluded=frac >= 0.15,
                match=ids[0] if unique else None,
                verified=unique and frac < 0.15,
            )
        )
    return results


def check(root):
    folder = root / "sweep"
    meta = json.loads((folder / "camera.json").read_text())
    revision = meta.get("revision", 1)
    path = trajectory(revision)
    ticks = path["ticks"]
    if not (
        meta["profile"] == ADV45
        and meta["scenes"] == list(trials(revision))
        and meta["ticks"] == ticks
        and meta["training_ready"] is False
        and meta["convention"] == "opengl"
        and np.allclose(meta["rotation"], VIEW.quaternion, atol=1e-5, rtol=0)
        and np.allclose(meta["position"], VIEW.position, atol=1e-5, rtol=0)
    ):
        raise ValueError("sweep calibration or sequence mismatch")
    for i in range(len(meta["scenes"])):
        base = folder / str(i)
        joints = np.asarray(json.loads((base / "joints.json").read_text()))
        if (
            joints.shape != (ticks[-1] - ticks[0] + 1, 7)
            or not np.isfinite(joints).all()
            or not all(
                (base / f"{t}_front.png").is_file()
                for t in (ticks if revision == 3 else range(ticks[0], ticks[-1] + 1))
            )
        ):
            raise ValueError("incomplete arm log or RGB sequence")
        for t in ticks:
            if not (base / f"{t}_wrist.png").is_file():
                raise ValueError("missing wrist")
    return meta


def review(root, worker, *, source):
    meta = check(root)
    out = root / "audit"
    out.mkdir()
    summary = dict(training_ready=False, source=source, scenes=[])
    panels = []
    for i, scene in enumerate(meta["scenes"]):
        folder = root / "sweep" / str(i)
        joints = np.asarray(json.loads((folder / "joints.json").read_text()))
        rows = []
        tiles = []
        for phase, tick in zip(PHASES, meta["ticks"], strict=True):
            with Image.open(folder / f"{tick}_front.png") as image:
                front = np.asarray(image)
            if front.shape != (480, 640, 3) or front.dtype != np.uint8:
                raise ValueError("unexpected front frame")
            start = perf_counter()
            matches = list(worker.infer(front, PROMPTS, 0.55))
            elapsed = round(1000 * (perf_counter() - start), 2)
            row = dict(
                phase=phase,
                tick=tick,
                sam_ms=elapsed,
                detections=[dict(color=c, score=float(s)) for c, s, m in matches],
            )
            np.savez_compressed(
                out / f"{i}_{phase}.npz",
                **{f"mask_{j}": m for j, (_, _, m) in enumerate(matches)},
            )
            filtered = bowl_consensus(front, matches)
            if phase == "before":
                anchor, reference = front, filtered
            row["unique_masks"] = len(filtered)
            row["association"] = audit(anchor, front, reference, filtered)
            q = joints[tick - meta["ticks"][0]]
            try:
                check_arm(q)
                row["arm_clear"] = True
            except Reobserve:
                row["arm_clear"] = False
            if phase in ("before", "after"):
                row["plan"], _, _ = replay(dict(front=front), q, None, ADV45, matches)
            else:
                sensor = Perception(
                    SimpleNamespace(infer=lambda *a, ms=matches: ms),
                    None,
                    15,
                    profile=ADV45,
                )
                try:
                    tops = sensor.scan(front, tick, {}, lambda t=tick: t)
                    row["pickable_tops"] = sum(bool(t.pickable) for t in tops)
                except Reobserve as exc:
                    row["reject"] = str(exc)
            rows.append(row)
            tile = front[150:390, 80:560].copy()
            for _, _, m in matches:
                contours, _ = cv2.findContours(
                    m[150:390, 80:560].view(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                cv2.drawContours(tile, contours, -1, (12, 248, 218), 1)
            tile = cv2.resize(tile, (320, 160), interpolation=cv2.INTER_AREA)
            n = sum(v["occluded"] for v in row["association"])
            label = f"{i + 1} {phase}   masks {len(matches)}   changed {n}"
            bar = np.full((28, 320, 3), (15, 34, 49), np.uint8)
            cv2.putText(
                bar,
                label,
                (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.47,
                (213, 250, 246),
                1,
                cv2.LINE_AA,
            )
            tiles.append(np.vstack((bar, tile)))
        summary["scenes"].append(dict(**scene, views=rows))
        panels.append(np.hstack(tiles))
        (out / f"{i}.json").write_text(
            json.dumps(summary["scenes"][-1], indent=2, allow_nan=False)
        )
        print(i, scene["seed"], [len(v["detections"]) for v in rows], flush=True)
    Image.fromarray(np.vstack(panels)).save(out / "comparison.png")
    (out / "review.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    from foodcourt_v2.sam31_worker import Sam31Process

    parser = argparse.ArgumentParser()
    for opt in ("root", "python", "checkpoint"):
        parser.add_argument("--" + opt, type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("EXPCTL_STAGE") != "sam31-shadow":
        parser.error("requires a dedicated expctl stage")
    check(args.root)
    with closing(Sam31Process(args.python, args.checkpoint)) as worker:
        review(args.root, worker, source="SAM 3.1")
