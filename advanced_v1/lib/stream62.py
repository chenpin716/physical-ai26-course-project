"""Lossless two-camera V1 blocks. Shuffle only within each resident block."""

import hashlib
import os
from pathlib import Path
from itertools import zip_longest

import av
import numpy as np
import torch

from cache_io import admit, check, groups


def encode(path, frames):
    """One 30 Hz RGB stream. Check every decoded pixel before publishing."""
    sha = hashlib.sha256()
    if path.exists():
        raise FileExistsError(path)
    count = 0
    with av.open(str(path), "w") as video:
        stream = video.add_stream("libx264rgb", rate=30)
        stream.width, stream.height = 640, 480
        stream.pix_fmt = "rgb24"
        stream.options = {"crf": "0", "preset": "fast", "threads": "2", "g": "30"}
        for im in frames:
            if im.shape != (480, 640, 3) or im.dtype != np.uint8:
                raise ValueError("invalid RGB")
            im = np.ascontiguousarray(im)
            sha.update(im)
            frame = av.VideoFrame.from_ndarray(im, format="rgb24")
            frame.pts = count
            video.mux(stream.encode(frame))
            count += 1
        video.mux(stream.encode())
    back = hashlib.sha256()
    if not count:
        raise ValueError("empty stream")
    for im in decode(path, count):
        back.update(im)
    if back.digest() != sha.digest():
        raise ValueError("video RGB mismatch")
    return count, sha.hexdigest()


def decode(path, count):
    seen = 0
    with av.open(str(path)) as source:
        source.streams.video[0].thread_count = 3
        for f in source.decode(video=0):
            if (
                f.pts is None
                or f.pts * f.time_base * 30 != seen
                or (f.width, f.height) != (640, 480)
                or seen >= count
            ):
                raise ValueError("RGB timestamp or resolution")
            yield f.to_ndarray(format="rgb24")
            seen += 1
    if seen != count:
        raise ValueError("short stream")


def blocks(lengths, limit=10000):
    if not lengths or any(type(n) is not int or not 32 <= n <= limit for n in lengths):
        raise ValueError("invalid episode size")
    # Use a deterministic shuffled order for the first upload.
    out, batch, total = [], [], 0
    for i in torch.randperm(
        len(lengths), generator=torch.Generator().manual_seed(1217450)
    ).tolist():
        if total + lengths[i] > limit:
            out.append(batch)
            batch, total = [], 0
        batch.append(i)
        total += lengths[i]
    return out + [batch]


class BlockOrder:
    def __init__(self, lengths, batch=32, limit=10000):
        self.lengths = lengths
        self.offsets = np.cumsum([0] + lengths)
        self.blocks = blocks(lengths, limit)
        self.batch = batch
        self.group = np.empty(sum(lengths), dtype=np.int32)
        self.local = np.empty(sum(lengths), dtype=np.int32)
        self.steps = 0
        for k, ids in enumerate(self.blocks):
            ix = self.indices(ids)
            self.steps += (len(ix) + batch - 1) // batch
            self.group[ix] = k
            self.local[ix] = np.arange(len(ix))

    def indices(self, ids):
        return np.concatenate([np.arange(*self.offsets[i : i + 2]) for i in ids])

    def schedule(self, rank):
        if rank not in (0, 1):
            raise ValueError("two ranks only")
        result = []
        for e in range(3):
            rng = torch.Generator().manual_seed(1217450 + e)
            # Keep initial upload order. Later epochs read verified node-local copies.
            order = (
                range(len(self.blocks))
                if not e
                else torch.randperm(len(self.blocks), generator=rng).tolist()
            )
            for k in order:
                ix = torch.from_numpy(self.indices(self.blocks[k]))
                seq = ix[torch.randperm(len(ix), generator=rng)]
                result.extend(
                    t[rank::2]
                    for t in torch.tensor_split(
                        seq, (len(ix) + self.batch - 1) // self.batch
                    )
                )
        return result


class Paired:
    def __init__(self, root, spec):
        self.root = root
        self.order = BlockOrder(spec["lengths"])
        if (
            spec["groups"] != self.order.blocks * 3
            or sum(spec["lengths"]) != spec["frames"]
        ):
            raise ValueError("unexpected schedule")
        self.table = groups(root)
        self.current = None
        self.data = None

    def load(self, k, rank):
        ram = Path(os.environ["ADV45_RGB"])
        files = self.table[k]
        admit(self.root / "cache", ram, k, rank, files)
        check(ram, files)
        ids = self.order.blocks[k]
        self.data = None
        self.current = None
        total = sum(self.order.lengths[i] for i in ids)
        data = np.empty((total, 480, 1280, 3), np.uint8)
        t = 0
        for i in ids:
            folder = ram / f"{i + 1:03}"
            n = self.order.lengths[i]
            for front, wrist in zip_longest(
                decode(folder / "front.mp4", n), decode(folder / "wrist.mp4", n)
            ):
                if front is None or wrist is None:
                    raise ValueError("camera mismatch")
                data[t, :, :640], data[t, :, 640:] = front, wrist
                t += 1
        if t != total:
            raise ValueError("missing frame")
        self.data, self.current = data, k

    def get(self, indices, rank):
        ix = indices.numpy()
        if (ix < 0).any() or (ix >= len(self.order.group)).any():
            raise ValueError("invalid frame")
        (group,) = np.unique(self.order.group[ix])
        if self.current != group:
            self.load(int(group), rank)
        return torch.from_numpy(self.data[self.order.local[ix]])
