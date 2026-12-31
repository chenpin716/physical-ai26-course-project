"""Original 200 V1 training layouts only. Never read a validation episode."""

from pathlib import Path
import json
from collections import Counter
import hashlib

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1] / "adv45-pi05-full-r9" / "admission.json"


def read(p):
    return json.loads(p.read_text())


def plan():
    rows = read(SOURCE)["rows"]
    panel = []
    for i, r in enumerate(rows, 1):
        p = Path(r["path"])
        task = r["task"]
        q = read(p / "fsm_quality.json")["items"]
        feedback = read(p / "feedback.json")["decisions"]
        if (
            i != task["index"]
            or len(q) != len(feedback)
            or len(q) != sum(task["counts"])
        ):
            raise ValueError("wrong episode")
        if (
            hashlib.sha256((p / "collection.json").read_bytes()).hexdigest()
            != r["collection_sha"]
        ):
            raise ValueError("changed collection")
        peak = max(x["neighbor_mm"] for x in q)
        changed = any(len({g["chosen"] for g in d["grasp"]}) > 1 for d in feedback)
        if peak > 10 or changed:
            panel.append(dict(task=task, neighbor_mm=peak, changed=changed))
    if len(rows) != 200 or len({r["task"]["layout"] for r in rows}) != 200:
        raise ValueError("wrong V1 pool")
    return panel


if __name__ == "__main__":
    panel = plan()
    (ROOT / "panel.json").write_text(json.dumps(panel, indent=2))
    print(
        "selected",
        len(panel),
        "items",
        sum(sum(x["task"]["counts"]) for x in panel),
        "distribution",
        Counter(sum(x["task"]["counts"]) for x in panel),
        "changes",
        sum(x["changed"] for x in panel),
    )
