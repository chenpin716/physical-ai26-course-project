"""Authenticated, per-scene RGB staging for a single two-rank allocation."""

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import time


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for piece in iter(lambda: src.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def groups(root=Path(".")):
    spec = json.loads((root / "dataset.json").read_text())
    result = []
    seen = set()
    for group in spec["groups"][: len(spec["groups"]) // 3]:
        files = {}
        for i in group:
            name = f"{i + 1:03}"
            if i in seen or spec["paths"][i] != "episodes/" + name:
                raise ValueError("invalid episode map")
            seen.add(i)
            meta = json.loads((root / spec["paths"][i] / "collection.json").read_text())
            for camera in ("front.mp4", "wrist.mp4"):
                files[name + "/" + camera] = meta["files"]["native/" + camera]
        result.append(files)
    if seen != set(range(200)):
        raise ValueError("incomplete RGB map")
    return result


def check(folder, files):
    for key, expected in files.items():
        p = folder / key
        if p.is_symlink() or not p.is_file() or digest(p) != expected:
            raise ValueError(f"invalid RGB {p}")


def recover(archive, folder, files):
    # R7/R8 are read-only. Recover only complete, expected members, even at EOF.
    wanted = {f"episodes/{key.replace('/', '/native/')}": key for key in files}
    try:
        with tarfile.open(archive, "r:") as source:
            for entry in source:
                if not entry.isfile() or entry.name not in wanted:
                    raise ValueError("unexpected member")
                key = wanted.pop(entry.name)
                dest = folder / key
                if dest.exists():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(entry) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)
                if digest(dest) != files[key]:
                    dest.unlink()
    except tarfile.ReadError:
        print("incomplete archive, checking each available file", flush=True)
    return [
        k for k in files if not (folder / k).is_file() or digest(folder / k) != files[k]
    ]


def publish(cache, n, files):
    check(cache / str(n), files)
    (cache / f"ready-{n}").touch(exist_ok=False)


def admit(cache, ram, n, rank, files, timeout=1800):
    deadline = time.monotonic() + timeout
    copied = ram / f"loaded-{n}"
    while not copied.is_file():
        if (cache / "failed").exists():
            raise RuntimeError("upload stopped")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"RGB group {n}")
        if rank == 0 and (cache / f"ready-{n}").is_file():
            folder = cache / str(n)
            for key in files:
                target = ram / key
                target.parent.mkdir(parents=True, exist_ok=True)
                with (folder / key).open("rb") as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
            check(ram, files)
            # Only these newly staged copies are disposable; originals stay intact.
            for key in files:
                (folder / key).unlink()
            (cache / f"free-{n}").touch(exist_ok=False)
            copied.touch(exist_ok=False)
        else:
            time.sleep(1)


if __name__ == "__main__":
    import sys

    cache = Path("cache")
    table = groups()
    if sys.argv[1] == "recover":
        for i, (run, slot) in enumerate(((7, 0), (7, 1), (8, 0))):
            source = Path(f"../adv45-pi05-full-r{run}/cache/{slot}.tar")
            missing = recover(source, cache / str(i), table[i])
            print("recover", i, "missing", missing, flush=True)
    elif sys.argv[1] == "publish":
        n = int(sys.argv[2])
        publish(cache, n, table[n])
    elif sys.argv[1] == "verify":
        for n in range(int(sys.argv[2])):
            if not (cache / f"ready-{n}").is_file():
                raise ValueError("missing gate")
            check(cache / str(n), table[n])
    else:
        raise ValueError("unknown mode")
