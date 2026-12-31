"""Does the policy use the target-relative numbers? Same images, same noise, shifted numbers.

A policy that uses them moves its predicted hand by a good part of the shift.
"""

import argparse
import json
from pathlib import Path

import numpy as np

SHIFTS = {"x+40mm": (0.04, 0, 0, 0, 0), "y+40mm": (0, 0.04, 0, 0, 0), "turn+30deg": (0, 0, 0, np.radians(30), 0)}


def response(base, moved, shift, fk):
    """Share of the shift that shows up in the hand pose at the end of each chunk (1 = follows fully)."""
    shift, out = np.asarray(shift, float), []
    for a, b in zip(base, moved):
        (xa, ra), (xb, rb) = fk(a[-1, :7]), fk(b[-1, :7])
        if shift[:2].any():
            out.append(float((xb - xa)[:2] @ shift[:2] / (shift[:2] @ shift[:2])))
        else:
            turn = np.arctan2(rb[1, 1], rb[0, 1]) - np.arctan2(ra[1, 1], ra[0, 1])
            out.append(float(np.angle(np.exp(1j * turn)) / shift[3]))
    return np.array(out)


def frames(dataset, count, seed=0):
    """Early approach frames: far enough from contact for the hand to be free to move."""
    import pandas as pd
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    table = pd.concat([pd.read_parquet(p, columns=["index", "subtask.phase", "observation.state"])
                       for p in sorted(Path(dataset).glob("data/*/*.parquet"))])
    state = np.stack(table["observation.state"])
    near = np.hypot(state[:, 9], state[:, 10])
    ok = table["index"].to_numpy()[(table["subtask.phase"] == 0) & (state[:, 13] == 1) & (near > 0.03) & (near < 0.15)]
    data = LeRobotDataset("local/check", root=dataset)
    for i in np.random.default_rng(seed).choice(ok, count, replace=False):
        r = data[int(i)]
        images = [(r[f"observation.images.{k}"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8) for k in ("front", "wrist")]
        yield *images, r["observation.state"].numpy(), r["task"]


def main():
    import torch
    from color16 import adv45_dual_mask as dm
    from eval_adv45_joint import JointActorAdv45

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=32)
    a = p.parse_args()
    actor = JointActorAdv45(a.checkpoint)
    if not actor.uses_target:
        raise SystemExit("this checkpoint has no target input")
    front, wrist, state, task = map(list, zip(*frames(a.dataset, a.count)))

    def run(shift):
        chunks = []
        for k in range(0, a.count, 8):
            torch.manual_seed(k)
            s = slice(k, k + 8)
            chunks.extend(actor.infer_batch(front[s], wrist[s], [x[:9] for x in state[s]], task[s],
                                            targets=[x[9:] + np.asarray(shift, np.float32) for x in state[s]]))
        return chunks

    base = run((0,) * 5)
    result = {}
    for name, shift in SHIFTS.items():
        r = response(base, run(shift), shift, dm.franka_hand_fk)
        result[name] = dict(median=round(float(np.median(r)), 3), p25=round(float(np.quantile(r, 0.25)), 3), p75=round(float(np.quantile(r, 0.75)), 3))
    a.out.write_text(json.dumps(dict(frames=a.count, share_of_shift_followed=result), indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
