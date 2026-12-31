"""Read-only CPU ablation. No closed-loop, collision or task success inference."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from connected.tcp import labels
from timing64 import timed_goal
from hybrid.motion import STEP, LIMITS


def report(row):
    p = Path(row["path"])
    with np.load(p / "actions.npz") as saved:
        q = saved["q"][:, :7].astype(float)
        a = saved["action"]
    v = np.diff(q, axis=0, prepend=q[:1])
    info = json.loads((p / "result.json").read_text())
    transit = np.zeros(len(a), bool)
    for phase in info["phases"]:
        transit[phase["frame"] :] = phase["phase"] in (0, 4, 7)
    edges = np.flatnonzero(np.diff(a[:, 7])) + 1
    event = -np.ones(len(q))
    for t in edges:
        event[t - 2 : t + 1] = 1
    z = labels(q, a, event)
    _, ok, base, start, reachable = timed_goal(q, v, z, transit)
    return {
        k: int(np.sum(x))
        for k, x in dict(
            frames=len(q),
            outside=(q < LIMITS[:, 0]).any(1) | (q > LIMITS[:, 1]).any(1),
            speed=(abs(v) > STEP).any(1),
            valid_start=start,
            ik_failed=~reachable,
            raw=base,
            timed=ok,
            edges=len(edges),
            edge_raw=base[edges],
            edge_timed=ok[edges],
        ).items()
    }


if __name__ == "__main__":
    rows = json.loads(Path("../../adv45-pi05-full-r9/admission.json").read_text())[
        "rows"
    ]
    with ProcessPoolExecutor(4) as pool:
        scores = list(pool.map(report, rows))
    Path("motion64.json").write_text(json.dumps(scores, indent=2))
    print(sum((Counter(x) for x in scores), Counter()))
