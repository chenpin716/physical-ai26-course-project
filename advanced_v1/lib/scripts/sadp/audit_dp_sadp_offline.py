#!/usr/bin/env python3
"""Offline audit of the DP+SADP Pick/Place switch rules on recorded FSM demos.

Replays each episode's finger widths and (forward-kinematics) hand positions through ``SADPSwitcher`` with the
episode's own object order, then compares every switch with the ground-truth unit boundary
(Pick = FSM stage 0-1, Place = stage 2-3). Reports missed/early switches and delays in frames.
"""

import argparse
import glob
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.datagen.relabel_pick_place_subtasks import _LABEL_TO_OBJ  # noqa: E402
from scripts.sadp.dp_sadp import DPActionPlanner, SADPSwitcher  # noqa: E402

# Franka Panda modified-DH (a, d, alpha); the hand body sits on the flange (d=0.107).
_DH = ((0.0, 0.333, 0.0), (0.0, 0.0, -math.pi / 2), (0.0, 0.316, math.pi / 2), (0.0825, 0.0, math.pi / 2),
       (-0.0825, 0.384, -math.pi / 2), (0.0, 0.0, math.pi / 2), (0.088, 0.0, math.pi / 2))
# Env-local robot base (tableware_sorting: pos (7.0, 2.4, 0.6), yaw +90 deg).
_BASE = np.array([7.0, 2.4, 0.6])
_BASE_R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _mdh(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    n = theta.shape[0]
    t = np.zeros((n, 4, 4))
    t[:, 0, 0], t[:, 0, 1], t[:, 0, 3] = ct, -st, a
    t[:, 1, 0], t[:, 1, 1], t[:, 1, 2], t[:, 1, 3] = st * ca, ct * ca, -sa, -sa * d
    t[:, 2, 0], t[:, 2, 1], t[:, 2, 2], t[:, 2, 3] = st * sa, ct * sa, ca, ca * d
    t[:, 3, 3] = 1.0
    return t


def hand_positions(q: np.ndarray) -> np.ndarray:
    """(N, 7) joint angles -> (N, 3) env-local panda_hand positions."""
    t = np.broadcast_to(np.eye(4), (q.shape[0], 4, 4)).copy()
    for i, (a, d, alpha) in enumerate(_DH):
        t = t @ _mdh(a, d, alpha, q[:, i])
    flange = t @ np.array([0.0, 0.0, 0.107, 1.0])
    return _BASE + flange[:, :3] @ _BASE_R.T


def object_of(fine: str) -> str:
    low = fine.lower()
    for label, obj in _LABEL_TO_OBJ.items():
        if label in low:
            return obj
    raise ValueError(fine)


def audit_episode(g: pd.DataFrame, planner: DPActionPlanner, rules: dict) -> list[dict]:
    objs = [object_of(t) for t in dict.fromkeys(g["subtask.fine_instruction"])]
    objs = list(dict.fromkeys(objs))
    units = [(o, k) for o in objs for k in ("pick", "place")]
    obj_idx = np.array([objs.index(object_of(t)) for t in g["subtask.fine_instruction"]])
    gt = 2 * obj_idx + (g["subtask.stage"].to_numpy() >= 2)
    state = np.stack(g["observation.state"].to_numpy())
    grips = state[:, 7:9].mean(axis=1)
    hands = hand_positions(state[:, :7])
    sw = SADPSwitcher(planner, **rules)
    sw.start([units])
    done = torch.zeros(1, dtype=torch.bool)
    ptr = np.zeros(len(g), dtype=int)
    for i in range(len(g)):
        sw.update([float(grips[i])], [hands[i].tolist()], done)
        ptr[i] = sw.envs[0].ptr
    out = []
    for k in range(1, len(units) + 1):
        gt_frames = np.nonzero(gt >= k)[0]
        gt_at = int(gt_frames[0]) if len(gt_frames) else len(g)  # last Place ends with the episode
        hit = np.nonzero(ptr >= k)[0]
        out.append({"unit": units[k - 1][1], "obj": units[k - 1][0], "gt": gt_at,
                    "fired": int(hit[0]) if len(hit) else None, "len": len(g),
                    "deferred": bool(sw.envs[0].deferred)})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=ROOT / "datasets/local/tableware-v3-30hz-dp300-cutlery231")
    p.add_argument("--rules", type=str, default="{}", help="JSON overrides for SADPSwitcher rules.")
    p.add_argument("--early_tol", type=int, default=3, help="Frames before the boundary still counted on time.")
    args = p.parse_args()
    cols = ["episode_index", "subtask.fine_instruction", "subtask.stage", "observation.state"]
    df = pd.concat(pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(str(args.dataset / "data/*/*.parquet"))))
    planner = DPActionPlanner(use_dp=False, instruction_mode="action")
    rows = []
    for ep, g in df.groupby("episode_index", sort=True):
        for r in audit_episode(g, planner, json.loads(args.rules)):
            rows.append({"episode": int(ep), **r})
    res = pd.DataFrame(rows)
    res["delay"] = res["fired"] - res["gt"]
    for unit in ("pick", "place"):
        u = res[res.unit == unit]
        missed = u["fired"].isna()
        early = (~missed) & (u["delay"] < -args.early_tol)
        d = u.loc[~missed & ~early, "delay"]
        print(f"{unit:5s} n={len(u)} missed={int(missed.sum())} early={int(early.sum())} "
              f"delay median={d.median():.0f} p90={d.quantile(.9):.0f} max={d.max():.0f} frames")
        for obj, uo in u.groupby("obj"):
            m, e = uo["fired"].isna(), (~uo["fired"].isna()) & (uo["delay"] < -args.early_tol)
            print(f"    {obj:10s} n={len(uo):3d} missed={int(m.sum()):3d} early={int(e.sum()):3d} "
                  f"median_delay={uo.loc[~m & ~e, 'delay'].median():.0f}")
    print("episodes with a defer:", int(res.groupby("episode")["deferred"].any().sum()))
    bad = res[res["fired"].isna() | (res["delay"] < -args.early_tol)]
    print("examples:", bad.head(8)[["episode", "unit", "obj", "gt", "fired", "len"]].to_dict("records"))


if __name__ == "__main__":
    main()
