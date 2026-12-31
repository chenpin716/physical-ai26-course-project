"""Second multi20 panel: same table sizes, stack heights and colour totals as eval143, new colours and positions."""

from collections import Counter
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval143"))
import panel143

PANEL = HERE / "fresh_panel.json"
SEED = 1932001


def design():
    """Redraw every colour until each appears 42 times, as in the first panel."""
    rng = random.Random(SEED)
    while True:
        out = {}
        for size, tables in panel143.DESIGN.items():
            out[size] = []
            for code, orange, white in tables:
                while True:
                    new = "".join(c if c == " " else rng.choice("BG") for c in code)
                    o = rng.randint(0, orange + white)
                    if max(new.count("B"), new.count("G"), o, orange + white - o) <= 4:
                        break
                out[size].append((new, o, orange + white - o))
        rows = [t for v in out.values() for t in v]
        totals = [sum(c.count(k) for c, _, _ in rows) for k in "BG"]
        totals += [sum(t[i] for t in rows) for i in (1, 2)]
        if totals == [42] * 4:
            return out


def build():
    from color16.layout import sample, BASKET_PROFILE
    from scale.plan import layout_hash

    if BASKET_PROFILE != "farther":
        raise ValueError("basket profile")
    jobs, tables = [], design()
    for repeat in range(4):
        for size in tables:
            code, orange, white = tables[size][repeat]
            columns = [[{"B": "black", "G": "gray"}[v] for v in column] for column in code.split()]
            counts = (code.count("B"), code.count("G"), orange, white)
            seed = SEED + len(jobs)
            scene = sample(*counts, seed=f"{seed}/0/0", stacks=dict(columns=columns))
            found = Counter(o.color for o in scene.items())
            if not scene.valid() or scene.margin() < 0 or sum(counts) != size or found != Counter(dict(zip(panel143.COLORS, counts))):
                raise ValueError(f"invalid scene {size}-{repeat + 1}")
            row = dict(id=f"f{size:02}-{repeat + 1}", seed=seed, counts=list(counts), columns=columns, layout=layout_hash(scene))
            jobs.append((row, scene, counts))
    return jobs


def panel():
    jobs = build()
    if [r for r, _, _ in jobs] != json.loads(PANEL.read_text()):
        raise ValueError("fresh panel drift")
    return jobs


if __name__ == "__main__":
    import sim143

    sim143.panel = panel
    sim143.run()
