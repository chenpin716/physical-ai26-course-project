"""Find largest single-step XY motions during opening, without inferring contact."""
import json
from pathlib import Path
import numpy as np


def summarize(path):
    with np.load(path / "release_trace.npz") as d:
        order = d["order"].tolist()
        actions = d["actions"]
        poses = d["objects_xyz_wxyz"]
        hand = d["hand_xyz_wxyz"]
        opening = d["finger_joints_m"].sum(axis=1)
        n = len(actions) + 1
        if d["reset"] or poses.shape != (n, len(order), 7) or hand.shape != (n, 7):
            raise ValueError("incomplete trace")
        if n != json.loads((path / "diagnostic.json").read_text())["steps"] + 1:
            raise ValueError("action count mismatch")
        shifts = np.linalg.norm(np.diff(poses[:, :, :2], axis=0), axis=2)
        events = []
        for i, uid in enumerate(order):
            idx = np.flatnonzero((actions[:, 0] == i) & (actions[:, 1] == 6))
            if len(idx) == 0:
                continue
            for j in range(i + 1):
                t = int(idx[shifts[idx, j].argmax()])
                events.append(dict(
                    active=uid, observed=order[j], step=t,
                    peak_xy_mm=round(float(shifts[t, j]) * 1000, 3),
                    finger_sum_mm=[round(float(v)*1000, 3) for v in opening[t:t+2]],
                    hand_dz_mm=round(float(hand[t+1, 2] - hand[t, 2])*1000, 3),
                ))
        return dict(official=False, valid_actions=n - 1, peaks=events)


if __name__ == "__main__":
    import sys
    folder = Path(sys.argv[1])
    data = summarize(folder)
    with (folder / "release_summary.json").open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
