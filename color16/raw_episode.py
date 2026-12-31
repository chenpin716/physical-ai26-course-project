"""Bounded pre-action pilot capture. Never a training dataset."""
import json
import shutil
from pathlib import Path
import numpy as np

FIELDS = {
    "front": (np.uint8, (480, 640, 3)), "wrist": (np.uint8, (480, 640, 3)),
    "joint_pos": (np.float32, (9,)), "action": (np.float32, (8,)),
}


class RawEpisode:
    def __init__(self, path, limit):
        self.path = Path(path)
        size = sum(np.dtype(dtype).itemsize * int(np.prod(shape)) for dtype, shape in FIELDS.values())
        if limit <= 0 or shutil.disk_usage(self.path.parent).free < size * limit + 2**30:
            raise ValueError("invalid episode capacity or insufficient free space")
        self.path.mkdir()
        self.files = {k: (self.path / (k + ".bin")).open("xb") for k in FIELDS}
        self.limit = limit
        self.count = 0

    def append(self, step, obs, action):
        if step != self.count or step >= self.limit:
            raise ValueError("unexpected step")
        batch = {}
        for name, (dtype, shape) in FIELDS.items():
            x = action if name == "action" else obs[name]
            if hasattr(x, "detach"):
                x = x.detach().cpu().numpy()
            if x.shape != (1, *shape) or x.dtype != dtype:
                raise ValueError(f"invalid {name} batch")
            if dtype == np.float32 and not np.isfinite(x).all():
                raise ValueError("nonfinite sample")
            batch[name] = np.ascontiguousarray(x)
        for name, x in batch.items():
            self.files[name].write(memoryview(x).cast("B"))
        self.count += 1

    def front_prefix(self):
        """A read-only view of completed frames, without publishing a manifest."""
        if not self.count:
            raise ValueError("empty capture")
        stream = self.files["front"]
        stream.flush()
        dtype, shape = FIELDS["front"]
        return np.memmap(stream.name, mode="r", dtype=dtype, shape=(self.count, *shape))

    def close(self, *, complete):
        for stream in self.files.values():
            stream.close()
        if complete and self.count:
            with (self.path / "manifest.json").open("x") as f:
                json.dump(dict(steps=self.count, fps=30, training_ready=False), f)


def read(path, steps):
    path = Path(path)
    header = json.loads((path / "manifest.json").read_text())
    if header != dict(steps=steps, fps=30, training_ready=False) or steps <= 0:
        raise ValueError("invalid raw manifest")
    result = {}
    for key, (dtype, shape) in FIELDS.items():
        p = path / (key + ".bin")
        if p.stat().st_size != steps * np.prod(shape) * np.dtype(dtype).itemsize:
            raise ValueError("raw size mismatch")
        result[key] = np.memmap(p, mode="r", dtype=dtype, shape=(steps, *shape))
    return result
