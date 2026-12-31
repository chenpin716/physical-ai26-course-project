"""Build the first four new demonstrations only after both pilot audits."""

import argparse
import json
from pathlib import Path
from camera.prepare import HOME
from pilot.prepare import SETS, prepare

TASKS = tuple((1217400 + n, (n,) * 4) for n in range(1, 5))


def check_pilots():
    path = HOME / "review/pilot"
    axes = json.loads((path / "axis_check.json").read_text())
    checked = set()
    for group in ("a", "b"):
        rows = json.loads((path / f"{group}.json").read_text())
        reader = json.loads((path / f"{group}-reader.json").read_text())
        for i, ((seed, counts), row) in enumerate(
            zip(SETS[group], rows, strict=True), 1
        ):
            root = Path(row["path"])
            sync = json.loads((root / "sync.json").read_text())
            result = json.loads((root / "result.json").read_text())
            if not (
                row["seed"] == seed == sync["seed"] == result["seed"]
                and tuple(sync["counts"]) == counts
                and row["items"] == sum(counts) == result["teacher_transfers"]
                and row["frames"]
                == sync["frames"]
                == sync["bindings"]
                == sync["reader_equal"]
                and not result["retry_frames"]
                and sync["passed"]
                and not sync["issues"]
            ):
                raise ValueError(f"pilot mismatch {group} {i}")
            checked.update(
                (group, i, e["frame"]) for e in result["phases"] if e["phase"] == 2
            )
        if not (
            reader["frames"] == sum(r["frames"] for r in rows)
            and reader["contacts"] == reader["cyan_preserved"] == 88
            and reader["near"] == sum(r["near"] for r in rows)
            and reader["horizon"] == 50
            and not reader["missing"]
        ):
            raise ValueError("reader audit incomplete")
    if (
        len(axes) != 88
        or len(checked) != 88
        or {(g, i, t) for g, i, t, _, hits in axes if hits > 0} != checked
    ):
        raise ValueError("incomplete 3px axis check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("revision", type=int)
    parser.add_argument("--start", type=int, default=1)
    args = parser.parse_args()
    check_pilots()
    prepare("c1", args.revision, args.start, collection=TASKS)
