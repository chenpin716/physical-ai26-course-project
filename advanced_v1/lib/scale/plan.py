"""Freeze V1 training scenes before observing any outcomes."""

from collections import Counter
from itertools import product
import hashlib
import json
from pathlib import Path
import random
from color16.layout import sample
from series.prepare import TASKS

BASE = Path("/mnt/data2tb/adv45-v1-train-200-1218")
PLAN = Path(__file__).resolve().parents[1] / "review/scale/scenes.json"
QUOTAS = (8, 8, 8, 8, 10, 12, 12, 30, 10, 10, 10, 26, 10, 10, 8, 20)


def layout_hash(scene):
    signature = sorted(
        (obj.color, obj.level, round(obj.x * 1000), round(obj.y * 1000))
        for obj in scene.items()
    )
    return hashlib.sha256(json.dumps(signature).encode()).hexdigest()


def describe(index, seed, counts, varied):
    scene = sample(*counts, seed=f"{seed}/0/0", stacks="varied" if varied else None)
    if not scene.valid() or scene.margin() < 0:
        raise ValueError(f"invalid layout {seed}")
    stacks = [
        tuple(name.split("_")[0] for name in obj.names)
        for obj, x, y in scene.rows
        if obj.names[0].split("_")[0] in ("black", "gray")
    ]
    return dict(
        index=index,
        seed=seed,
        counts=list(counts),
        varied=varied,
        layout=layout_hash(scene),
        mixed=any(len(set(c)) > 1 for c in stacks),
        heights=sorted(map(len, stacks)),
    )


def build():
    rng = random.Random(1218200)
    rows = [describe(i, s, c, False) for i, (s, c) in enumerate(TASKS, 1)]
    used = Counter(tuple(r["counts"]) for r in rows)
    balance = [sum(c[j] * n for c, n in used.items()) for j in range(4)]
    sizes = [
        n for n, quota in enumerate(QUOTAS, 1) for _ in range(quota - int(n % 4 == 0))
    ]
    rng.shuffle(sizes)
    # Interleave sparse, mixed and dense scenes immediately, then shuffle the rest.
    head = [4, 8, 6, 12, 3, 10, 16, 7]
    for n in head:
        sizes.remove(n)
    for i, n in enumerate(head + sizes, 5):
        pool = [c for c in product(range(5), repeat=4) if sum(c) == n]
        rng.shuffle(pool)
        counts = min(
            pool, key=lambda c: (used[c], sum((a + b) ** 2 for a, b in zip(balance, c)))
        )
        used[counts] += 1
        balance = [a + b for a, b in zip(balance, counts)]
        rows.append(describe(i, 1218000 + i, counts, i % 3 != 0))
    if (
        len(rows) != 200
        or len({r["layout"] for r in rows}) != 200
        or len({r["seed"] for r in rows}) != 200
    ):
        raise ValueError("duplicate or incomplete plan")
    return rows


def summary(rows):
    return dict(
        scenes=len(rows),
        unique_counts=len({tuple(r["counts"]) for r in rows}),
        items=sum(sum(r["counts"]) for r in rows),
        totals=[sum(r["counts"][j] for r in rows) for j in range(4)],
        sizes=dict(sorted(Counter(sum(r["counts"]) for r in rows).items())),
        mixed=sum(r["mixed"] for r in rows),
        heights=dict(Counter(n for r in rows for n in r["heights"])),
    )


if __name__ == "__main__":
    rows = build()
    print(summary(rows))
    print([(x["index"], x["counts"], x["mixed"], x["heights"]) for x in rows[4:12]])
    with PLAN.open("x") as f:
        json.dump(rows, f, indent=2)
