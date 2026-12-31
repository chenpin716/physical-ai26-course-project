"""Convert a verified V1 native capture into current RGB prompts and full TCP targets."""

from dataclasses import replace
from pathlib import Path
import json
import shutil
import sys

import cv2
import numpy as np
from hybrid.records import decode, rows, frames, sha
from connected.tcp import labels
from render44 import slot_mask, render
from stream62 import encode

HERE = Path(__file__).resolve().parent
ADMISSION = HERE.parents[1] / "adv45-pi05-full-r9/admission.json"
PANEL = HERE.parent / "reuse63/panel.json"
PHASES = ("approach", "align", "close", "lift", "carry", "lower", "release", "retreat")


def read(p):
    return json.loads(p.read_text())


def reference():
    jobs = read(ADMISSION)["rows"]
    if len(jobs) != 200 or len({r["task"]["layout"] for r in jobs}) != 200:
        raise ValueError("original V1 split")
    return {r["task"]["index"]: r for r in jobs}


def checked(row):
    root = Path(row["path"])
    task = row["task"]
    if sha(root / "collection.json") != row["collection_sha"]:
        raise ValueError("receipt mismatch")
    c = read(root / "collection.json")
    if (
        c["counts"] != task["counts"]
        or c["seed"] != task["seed"]
        or c["policy_evaluation"]
        or c["rows"] != row["frames"]
        or c["official"]
    ):
        raise ValueError("incompatible source")
    for name in (
        "native/frames.parquet",
        "native/guides.parquet",
        "native/verified.json",
        "native/front.mp4",
        "native/wrist.mp4",
        "result.json",
        "fsm_quality.json",
        "feedback.json",
    ):
        if sha(root / name) != c["files"][name]:
            raise ValueError("source drift " + name)
    result = read(root / "result.json")
    quality = read(root / "fsm_quality.json")["items"]
    if (
        result["teacher_transfers"] != sum(task["counts"])
        or result["retry_frames"]
        or result["steps"] > result["limit"]
        or len(quality) != sum(task["counts"])
        or min(r["lift_mm"] for r in quality) < 40
        or (root / "failure.log").exists()
        or (root / "rejected.json").exists()
    ):
        raise ValueError("missing successful physical demonstration")
    return root / "native"


def targets(records, count):
    # Native actions are FSM references. Do not treat them as pre-checked IK outputs.
    n = len(records)
    q = np.array([r["state"] for r in records], np.float32)
    a = np.array([r["action"] for r in records], np.float32)
    if (
        q.shape != (n, 9)
        or a.shape != (n, 8)
        or not np.isfinite(q).all()
        or not np.isfinite(a).all()
        or not (np.abs(a[:, 7]) == 1).all()
        or [r["tick"] for r in records] != list(range(n))
    ):
        raise ValueError("state or action stream")
    change = [
        i
        for i, r in enumerate(records)
        if i == 0
        or (r["phase"], r["revision"])
        != (records[i - 1]["phase"], records[i - 1]["revision"])
    ]
    if [(records[j]["revision"], records[j]["phase"]) for j in change] != [
        (i, p) for i in range(count) for p in PHASES
    ]:
        raise ValueError("incomplete full motion")
    change.append(n)
    action = np.empty((n, 50, 8), np.float32)
    weight = np.empty((n, 50), np.float32)
    for k in range(0, len(change) - 1, 4):
        lo, hi = change[k], change[k + 4]
        initial = 1 if k % 8 == 0 else -1
        command = records[lo]["command"]
        if any(r["command"] != command for r in records[lo:hi]) or command.startswith(
            "Pick "
        ) != (initial == 1):
            raise ValueError("command sequence")
        signs = a[lo:hi, 7]
        (edge,) = np.flatnonzero(np.diff(signs)) + 1
        if signs[0] != initial or signs[-1] != -initial or lo + edge != change[k + 2]:
            raise ValueError("invalid grip transition")
        t = np.arange(hi - lo) - edge
        event = np.where((t >= -2) & (t <= 0), 1.0, -1.0)
        w = np.select(
            [t == 0, (t >= -12) & (t < 0), (t > 0) & (t <= 6)], [4.0, 2.0, 1.5], 1.0
        )
        idx = np.arange(hi - lo)[:, None] + np.arange(50)
        mask = idx < hi - lo
        idx = idx.clip(max=hi - lo - 1)
        z = labels(
            np.repeat(q[lo:hi, :7], 50, axis=0), a[lo + idx.ravel()], event[idx.ravel()]
        )
        action[lo:hi] = z.reshape(-1, 50, 8)
        weight[lo:hi] = w[idx] * mask
    if not np.isfinite(action).all():
        raise ValueError("invalid relative command")
    return q, action, weight


def guided_frames(src, records):
    from itertools import zip_longest

    for f, tag, r in zip_longest(
        frames(src / "front.mp4"), rows(src / "guides.parquet"), records
    ):
        if f is None or tag is None or r is None:
            raise ValueError("unpaired image")
        g = decode(tag)
        if (
            g.tick != r["tick"]
            or g.cue.text != r["command"]
            or not g.cue.uid.endswith(f"-t{r['revision']:02d}")
        ):
            raise ValueError("stale prompt")
        if not g.cue.text.startswith("Pick "):
            g = replace(g, mask=slot_mask(g.cue))
        yield render(f, g)


def one(job):
    row, out = job
    cv2.setNumThreads(1)
    i = row["task"]["index"]
    folder = out / f"{i:03d}"
    folder.mkdir()
    src = checked(row)
    rec = list(rows(src / "frames.parquet"))
    q, a, w = targets(rec, sum(row["task"]["counts"]))
    np.savez(folder / "windows.npz", state=q, action=a, weight=w)
    (folder / "commands.json").write_text(json.dumps([r["command"] for r in rec]))
    n, h = encode(folder / "front.mp4", guided_frames(src, rec))
    if n != row["frames"]:
        raise ValueError("frame count")
    shutil.copyfile(src / "wrist.mp4", folder / "wrist.mp4")
    if (
        sha(folder / "wrist.mp4")
        != read(src.parent / "collection.json")["files"]["native/wrist.mp4"]
    ):
        raise ValueError("wrist mismatch")
    receipt = dict(
        source=row,
        frames=n,
        front_rgb=h,
        files={p.name: sha(p) for p in folder.iterdir()},
    )
    (folder / "verified.json").write_text(json.dumps(receipt))
    return i, n


def prepare(out):
    from concurrent.futures import ProcessPoolExecutor, as_completed

    out = Path(out)
    if not out.parent.is_mount() or shutil.disk_usage(out.parent).free < 200 * 2**30:
        raise ValueError("storage")
    out.mkdir()
    skip = {r["task"]["index"] for r in read(PANEL)}
    table = reference()
    good = {}
    rejected = {}
    with ProcessPoolExecutor(4) as pool:
        work = {
            pool.submit(one, (row, out)): i for i, row in table.items() if i not in skip
        }
        for job in as_completed(work):
            i = work[job]
            try:
                _, n = job.result()
                good[i] = n
                print("verified", i, n, flush=True)
            except Exception as exc:
                rejected[i] = repr(exc)
                print("rejected", i, repr(exc), flush=True)
    report = dict(
        converted=len(good),
        frames=sum(good.values()),
        rejected=rejected,
        reserved=sorted(skip),
        episodes=good,
    )
    (out / "converted.json").write_text(json.dumps(report, indent=2))
    if rejected or len(good) != 164:
        raise RuntimeError("incomplete conversion")


if __name__ == "__main__":
    prepare(sys.argv[1])
