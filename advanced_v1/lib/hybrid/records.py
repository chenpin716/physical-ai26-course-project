"""Lossless CPU staging. This format is separate from the final LeRobot export."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import zlib
import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from camera import BASE, ADV45
from color16.controller import Cue
from color16.raw_episode import FIELDS
from .vision import Guide, SHAPE, COMMANDS

DEMO_SCOPE = "adv45-v1-demonstration"
VERSION = "v1-clean-1"
FILES = ("front.mp4", "wrist.mp4", "frames.parquet", "guides.parquet")
SCHEMA = pa.schema(
    [
        ("tick", pa.int64()),
        ("time_ns", pa.int64()),
        ("state", pa.list_(pa.float32(), 9)),
        ("action", pa.list_(pa.float32(), 8)),
        ("owner", pa.string()),
        ("phase", pa.string()),
        ("revision", pa.int64()),
        ("command", pa.string()),
    ]
)
SIDE = pa.schema([("tick", pa.int64()), ("mask", pa.binary()), ("prompt", pa.string())])


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(name, value):
    dtype, shape = FIELDS[name]
    if (
        value.shape != shape
        or value.dtype != dtype
        or (dtype == np.float32 and not np.isfinite(value).all())
    ):
        raise ValueError(name)


def encode(g):
    if (
        g.mask.shape != SHAPE
        or g.mask.dtype != bool
        or not g.mask.any()
        or g.cue.text not in COMMANDS
    ):
        raise ValueError("mask or command")
    prompt = dict(
        profile=g.profile,
        cue=asdict(g.cue),
        arcs=g.arcs,
        point=g.point,
        axis=g.axis,
        choice=g.choice,
        rim=g.rim,
    )
    if g.axis_width != 2:
        prompt["axis_width"] = g.axis_width
    return dict(
        tick=g.tick,
        mask=zlib.compress(np.packbits(g.mask).tobytes(), 1),
        prompt=json.dumps(prompt, allow_nan=False),
    )


def decode(row):
    d = json.loads(row["prompt"])
    raw = np.frombuffer(zlib.decompress(row["mask"]), np.uint8)
    mask = np.unpackbits(raw).reshape(SHAPE).view(bool)
    return Guide(
        row["tick"],
        Cue(**d["cue"]),
        mask,
        tuple(d["arcs"]),
        tuple(d["point"]),
        tuple(map(tuple, d["axis"])),
        d["choice"],
        d.get("profile", BASE),
        tuple(d.get("rim", ())),
        d.get("axis_width", 2),
    )


class EpisodeWriter:
    def __init__(self, path, scene, split, source, versions):
        if (
            split not in ("train", "validation", "test", "fixture", "pilot")
            or not scene
            or not versions
        ):
            raise ValueError("missing provenance")
        if split == "pilot" and (
            versions.get("front_camera") != ADV45
            or versions.get("scope") != "review-only"
        ):
            raise ValueError("pilot requires isolated Adv45 review")
        if source != ("fixture" if split == "fixture" else "native-pre-action"):
            raise ValueError("legacy data prohibited")
        self.root = Path(path)
        self.root.mkdir()
        self.meta = dict(
            version=VERSION,
            scene=scene,
            split=split,
            source=source,
            versions=versions,
            fps=30,
            training_ready=False,
        )
        self.defer_replay = False
        self.count = 0
        self.videos = []
        self.tables = []
        self.pending = [[], []]
        self.hashes = [hashlib.sha256(), hashlib.sha256()]
        for name in FILES[:2]:
            out = av.open(str(self.root / name), "w")
            stream = out.add_stream("libx264rgb", rate=30)
            stream.width, stream.height = 640, 480
            stream.pix_fmt = "rgb24"
            stream.options = {"crf": "0", "preset": "veryfast", "threads": "1"}
            self.videos.append((out, stream))
        for name, schema in zip(FILES[2:], (SCHEMA, SIDE)):
            self.tables.append(
                pq.ParquetWriter(self.root / name, schema, compression="zstd")
            )

    def append(self, front, wrist, state, action, guide, owner, phase, revision):
        if guide.profile != self.meta["versions"].get("front_camera", BASE) or (
            guide.profile != BASE
            and self.meta["split"] not in ("fixture", "pilot")
            and not (
                guide.profile == ADV45
                and self.meta["split"] == "train"
                and self.meta["versions"].get("scope") == DEMO_SCOPE
                and self.meta["versions"].get("axis_width") == 3
                and guide.axis_width == 3
            )
        ):
            raise ValueError("unapproved front camera for collection")
        for key, val in zip(
            ("front", "wrist", "joint_pos", "action"), (front, wrist, state, action)
        ):
            check(key, val)
        if (
            guide.tick != self.count
            or owner not in ("planner", "policy")
            or not phase
            or revision < 0
        ):
            raise ValueError("frame mismatch")
        # Tripwire for accidental reuse of the old exact overlay. Provenance is mandatory too.
        tag = encode(guide)
        if np.count_nonzero(np.all(front[guide.mask] == [0, 255, 255], axis=1)) >= 3:
            raise ValueError("already prompted")
        for (out, stream), h, image in zip(self.videos, self.hashes, (front, wrist)):
            x = np.ascontiguousarray(image)
            h.update(x)
            f = av.VideoFrame.from_ndarray(x, format="rgb24")
            f.pts = self.count
            for packet in stream.encode(f):
                out.mux(packet)
        self.pending[0].append(
            dict(
                tick=self.count,
                time_ns=round(self.count * 1e9 / 30),
                state=state.copy(),
                action=action.copy(),
                owner=owner,
                phase=phase,
                revision=revision,
                command=guide.cue.text,
            )
        )
        self.pending[1].append(tag)
        self.count += 1
        if self.count % 128 == 0:
            self.flush()

    def flush(self):
        for writer, rows, schema in zip(self.tables, self.pending, (SCHEMA, SIDE)):
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                rows.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc, *args):
        self.flush()
        for table in self.tables:
            table.close()
        for out, stream in self.videos:
            for packet in stream.encode():
                out.mux(packet)
            out.close()
        if exc is None and self.count:
            self.meta.update(
                frames=self.count,
                raw_sha=[h.hexdigest() for h in self.hashes],
                files={f: sha(self.root / f) for f in FILES},
            )
            if not self.defer_replay:
                for _ in replay(self.root, self.meta):
                    pass
            elif (
                self.meta["split"] != "train"
                or self.meta["versions"].get("scope") != DEMO_SCOPE
            ):
                raise ValueError("deferred replay requires Adv45 collection")
            with (self.root / self.metadata_file).open("x") as out:
                json.dump(self.meta, out, allow_nan=False, indent=2)

    @property
    def metadata_file(self):
        return "recorded.json" if self.defer_replay else "verified.json"


def frames(path):
    with av.open(str(path)) as src:
        src.streams.video[0].thread_type = "AUTO"
        src.streams.video[0].thread_count = 3
        for i, f in enumerate(src.decode(video=0)):
            if f.pts * f.time_base * 30 != i:
                raise ValueError("video timestamp mismatch")
            yield f.to_ndarray(format="rgb24")


def rows(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        yield from batch.to_pylist()


def replay(path, meta=None):
    from itertools import zip_longest

    p = Path(path)
    if meta is None:
        meta = json.loads((p / "verified.json").read_text())
    if meta["version"] != VERSION or meta["files"] != {f: sha(p / f) for f in FILES}:
        raise ValueError("artifact digest mismatch")
    hashes = [hashlib.sha256(), hashlib.sha256()]
    streams = [frames(p / f) for f in FILES[:2]] + [rows(p / f) for f in FILES[2:]]
    for i, (front, wrist, row, tag) in enumerate(zip_longest(*streams)):
        if (
            any(x is None for x in (front, wrist, row, tag))
            or row["tick"] != i
            or tag["tick"] != i
            or row["time_ns"] != round(i * 1e9 / 30)
        ):
            raise ValueError("missing or shifted sample")
        g = decode(tag)
        if row["command"] != g.cue.text:
            raise ValueError("cue mismatch")
        for h, x in zip(hashes, (front, wrist)):
            h.update(np.ascontiguousarray(x))
        yield front, wrist, row, g
    if i + 1 != meta["frames"] or [h.hexdigest() for h in hashes] != meta["raw_sha"]:
        raise ValueError("RGB round-trip failed")
