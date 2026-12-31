"""Frozen V1 development layouts. Only the simulator and offline auditor load scenes."""

import json
import os
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
PANEL = HERE / "panels" / "multi20_panel_a.json"
SINGLE = HERE / "panels" / "single16_panel.json"
TRAIN = Path(os.environ.get("ADV45_TRAIN_VERIFICATION", ""))
COLORS = ("black", "gray", "orange", "white")
# Space-separated columns of bowls, bottom to top. Last two numbers are cup counts.
DESIGN = {
    2: [("B", 1, 0), ("G", 0, 1), ("BG", 0, 0), ("", 1, 1)],
    4: [("B G", 1, 1), ("GB", 1, 1), ("BB", 2, 0), ("G G", 0, 2)],
    8: [("BB GG", 2, 2), ("BGB B", 1, 3), ("B GGG", 3, 1), ("GBGB", 2, 2)],
    12: [("BBB GGG", 3, 3), ("BGBB GG", 2, 4), ("GGBG BB", 4, 2), ("BGG GBB", 3, 3)],
    16: [
        ("BBBB GGGG", 4, 4),
        ("BGBG GBGB", 4, 4),
        ("BBGG BBGG", 4, 4),
        ("GBBB BGGG", 4, 4),
    ],
}


def build():
    from color16.layout import sample, BASKET_PROFILE
    from scale.plan import layout_hash

    if BASKET_PROFILE != "farther":
        raise ValueError("basket profile")
    jobs = []
    for repeat in range(4):
        for size, design in DESIGN.items():
            code, orange, white = design[repeat]
            columns = [
                [{"B": "black", "G": "gray"}[v] for v in column]
                for column in code.split()
            ]
            counts = (code.count("B"), code.count("G"), orange, white)
            seed = 1432001 + len(jobs)
            scene = sample(*counts, seed=f"{seed}/0/0", stacks=dict(columns=columns))
            if (
                not scene.valid()
                or scene.margin() < 0
                or sum(counts) != size
                or Counter(o.color for o in scene.items())
                != Counter(dict(zip(COLORS, counts)))
            ):
                raise ValueError("invalid scene")
            row = dict(
                id=f"n{size:02}-{repeat + 1}",
                seed=seed,
                counts=list(counts),
                columns=columns,
                layout=layout_hash(scene),
            )
            jobs.append((row, scene, counts))
    return jobs


def panel():
    jobs = build()
    if [r for r, _, _ in jobs] != json.loads(PANEL.read_text()):
        raise ValueError("development panel drift")
    return jobs


def audit(rows):
    singles = json.loads(SINGLE.read_text())
    excluded = {r["layout"] for cases in singles.values() for r in cases}
    training = {r["source"]["task"]["layout"] for r in json.loads(TRAIN.read_text())}
    keys = {r["layout"] for r in rows}
    totals = [sum(r["counts"][i] for r in rows) for i in range(4)]
    if (
        len(keys) != 20
        or keys & (excluded | training)
        or len(training) != 200
        or len(excluded) != 116
        or totals != [42] * 4
    ):
        raise ValueError("layout contamination, duplicates or imbalance")
    return dict(
        tables=len(keys),
        items=sum(totals),
        totals=dict(zip(COLORS, totals)),
        training=len(training),
        single=len(excluded),
        overlap=0,
    )


if __name__ == "__main__":
    rows = [r for r, _, _ in build()]
    print(audit(rows))
    with PANEL.open("x") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")
