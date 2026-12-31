"""Compare the recorded V1 mask prompts, decision log and physical task on every frame."""

from pathlib import Path
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import pyarrow.parquet as pq
from pool63 import SOURCE, read


def check(row):
    root = Path(row["path"])
    ds = read(root / "feedback.json")["decisions"]
    phases = read(root / "result.json")["phases"]
    guides = pq.read_table(
        root / "native/guides.parquet", columns=["tick", "prompt"]
    ).to_pydict()
    assert guides["tick"] == list(range(row["frames"]))
    bad = Counter()
    n = Counter()
    for j, d in enumerate(ds):
        a = phases[8 * j]["frame"]
        b = phases[8 * j + 4]["frame"]
        end = phases[8 * j + 8]["frame"] if j + 1 < len(ds) else row["frames"]
        chosen = d["grasp"][-1]["chosen"]
        for tick in range(a, end):
            g = json.loads(guides["prompt"][tick])
            c = g["cue"]
            if (
                c["text"] != phases[8 * j + 4 * (tick >= b)]["text"]
                or c["slot"] != d["slot"]
                or c["uid"] != f"{d['color']}-t{j:02d}"
            ):
                bad["instruction"] += 1
            if tick < b:
                if g["choice"] is None:
                    n["flow"] += 1
                    if tick == a:
                        bad["missing_start"] += 1
                elif g["choice"] != chosen:
                    bad["sector"] += 1
                else:
                    n["pick"] += 1
            else:
                n["place"] += 1
    return dict(index=row["task"]["index"], bad=dict(bad), counts=dict(n))


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(check, read(SOURCE)["rows"]))
    Path("guides.json").write_text(json.dumps(rows, indent=2))
    print("bad", len([x for x in rows if x["bad"]]), [x for x in rows if x["bad"]][:3])
    print(sum((Counter(x["counts"]) for x in rows), Counter()))
