"""Derive only the new front RGB videos. Source V1 motion, wrist and split are immutable."""

from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path
import json
import os
import sys
import cv2
from convert import read, reference, rows, decode, frames
from gates65 import requirements, BASE
from learning46 import sha
from stream62 import encode
from support69 import Support, STACK, VERSION

HERE = Path(__file__).resolve().parent
FIRST = BASE / "adv45-v1-rgbstack122-r1"
REST = BASE / "adv45-v1-rgbstack78-r1"
OLD = BASE / "adv45-v1-tcp-r1"
NEW = BASE / "adv45-v1-tcp-r2"


def direct():
    data = reference()
    issues, held = requirements(data)
    keep = sorted(set(data) - set(issues) - held)
    if len(keep) != 122 or sum(sum(data[i]["task"]["counts"]) for i in keep) != 892:
        raise ValueError("changed original split")
    return {i: data[i] for i in keep}


def render_frames(row, locks):
    native = Path(row["path"]) / "native"
    last = -1
    for i, (rgb, tag, r) in enumerate(
        zip_longest(
            frames(native / "front.mp4"),
            rows(native / "guides.parquet"),
            rows(native / "frames.parquet"),
        )
    ):
        if rgb is None or tag is None or r is None:
            raise ValueError("unpaired RGB")
        g = decode(tag)
        j = r["revision"]
        if (
            r["tick"] != i
            or g.tick != i
            or g.cue.text != r["command"]
            or not g.cue.uid.endswith(f"-t{j:02d}")
        ):
            raise ValueError("misaligned guide")
        if j != last:
            if j != last + 1:
                raise ValueError("noncontiguous transfer")
            last = j
            support = Support()
        _, prompted = support.paint(rgb, g)
        if g.cue.text == STACK:
            if i == support.stack_tick:
                locks.append(
                    dict(
                        uid=g.cue.uid,
                        slot=g.cue.slot,
                        level=g.cue.level,
                        start=i,
                        fallback_frames=0,
                    )
                )
            if support.offset is None:
                locks[-1]["fallback_frames"] += 1
            locks[-1].update(lock=support.lock_tick, offset=support.offset)
        yield prompted
    if last + 1 != sum(row["task"]["counts"]):
        raise ValueError("incomplete motion")


def one(args):
    row, root = args
    cv2.setNumThreads(1)
    idx = row["task"]["index"]
    p = Path(row["path"])
    if sha(p / "collection.json") != row["collection_sha"]:
        raise ValueError("source receipt")
    src = read(p / "collection.json")
    if (
        src["rows"] != row["frames"]
        or src["counts"] != row["task"]["counts"]
        or src["seed"] != row["task"]["seed"]
    ):
        raise ValueError("wrong layout")
    record = dict(
        source=row,
        mask_version=VERSION,
        renderer_sha=sha(HERE / "support69.py"),
        stacks=[],
    )
    n = sum(max(0, k - 1) for k in src["counts"][:2])
    if n:
        for key in (
            "native/front.mp4",
            "native/guides.parquet",
            "native/frames.parquet",
        ):
            if sha(p / key) != src["files"][key]:
                raise ValueError("source changed " + key)
        out = root / f"{idx:03d}.mp4"
        count, digest = encode(out, render_frames(row, record["stacks"]))
        if count != row["frames"] or len(record["stacks"]) != n:
            raise ValueError("missing stack cue")
        record.update(front_sha=sha(out), pixels=digest)
    (root / f"{idx:03d}.json").write_text(json.dumps(record, indent=2))
    print(
        "RGB",
        idx,
        n,
        sum(r["offset"] is not None for r in record["stacks"]),
        flush=True,
    )
    return record


def run(pool, root):
    if (
        not BASE.is_mount()
        or root not in (FIRST, REST)
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise RuntimeError("CPU-only on data disk")
    root.mkdir()
    with ProcessPoolExecutor(3) as workers:
        reports = list(workers.map(one, [(row, root) for row in pool.values()]))
    stacks = [s for r in reports for s in r["stacks"]]
    report = dict(
        episodes=list(pool),
        count=len(pool),
        frames=sum(r["frames"] for r in pool.values()),
        stacks=len(stacks),
        locked=sum(r["offset"] is not None for r in stacks),
        fallback_frames=sum(r["fallback_frames"] for r in stacks),
        records=reports,
    )
    (root / "summary.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k not in ("records", "episodes")})


if __name__ == "__main__":
    if sys.argv[1:] == ["first"]:
        run(direct(), FIRST)
    elif sys.argv[1:] == ["rest"]:
        frozen = direct()
        selected = {
            r["source"]["task"]["index"]: r["source"]
            for r in read(OLD / "verification.json")
        }
        if set(selected) != set(range(1, 201)) or any(
            selected[k] != v for k, v in frozen.items()
        ):
            raise ValueError("source selection drift")
        run({i: v for i, v in selected.items() if i not in frozen}, REST)
    else:
        raise ValueError("choose first or rest")
