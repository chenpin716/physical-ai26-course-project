#!/usr/bin/env python3
"""Create a Pick/Place action-level LeRobot v3 dataset view from a recorded tableware dataset.

Each object's four FSM stages become two switch units (no re-recording):
  - stage 0-1 (move above, grasp + lift)          -> "Pick the <object>."
  - stage 2-3 (carry above basket, lower + place) -> "Place the <object> into the <basket>."
The texts and task ids come from scripts/sadp/dp_sadp.py so training and rollout share one vocabulary.
``--boundaries sadp`` (default) cuts the units where the rollout's SADP switcher would switch on that demo
(replayed from finger width + forward-kinematics hand position), so training labels and rollout switches agree:
Pick ends once the held object is lifted, the next Pick starts at the release. ``--boundaries fsm`` uses stages.
``--coarse_ratio r`` trains one checkpoint for both ablation arms: each Pick/Place unit (episode, object, half)
keeps its coarse task text with probability r (a fixed per-unit draw), otherwise its Pick/Place text.
``--multi`` handles V2 (same-category instances): texts name the category ("Pick the cup."), boundaries are
the FSM stages, and the coarse draw is per (episode, subtask index, half) since one text repeats per instance.
Videos are hardlinked; the source dataset is not modified.
"""

import argparse
import json
from pathlib import Path
import random
import shutil
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.datagen.relabel_object_subtasks import _link_or_copy_tree  # noqa: E402
from scripts.sadp.dp_sadp import (  # noqa: E402
    OBJ_LABEL,
    PICK_PLACE_SUBTASKS,
    pick_instruction,
    place_instruction,
)

_LABEL_TO_OBJ = {label: obj for obj, label in OBJ_LABEL.items()}
# V2 categories: fine_instruction word -> basket (matches tableware_sorting_multi.layout.CATEGORY_TO_BASKET).
MULTI_BASKET = {"bowl": "green basket", "cup": "red basket", "utensil": "white basket"}
MULTI_SUBTASKS = tuple(t for w, b in MULTI_BASKET.items() for t in (f"Pick the {w}.", f"Place the {w} into the {b}."))


def multi_action_instruction(fine_text: str, stage: int) -> str:
    words = str(fine_text).lower().rstrip(".").split()
    word = next((w for w in MULTI_BASKET if w in words), None)
    if word is None:
        raise ValueError(f"Could not map fine_instruction to a V2 category: {fine_text!r}")
    return f"Pick the {word}." if int(stage) <= 1 else f"Place the {word} into the {MULTI_BASKET[word]}."


def action_instruction(fine_text: str, stage: int) -> str:
    low = str(fine_text).lower()
    for label, obj in _LABEL_TO_OBJ.items():
        if label in low:
            return pick_instruction(obj) if int(stage) <= 1 else place_instruction(obj)
    raise ValueError(f"Could not map fine_instruction to an object: {fine_text!r}")


def relabel_frame(df: pd.DataFrame, multi: bool = False) -> pd.Series:
    fn = multi_action_instruction if multi else action_instruction
    return pd.Series(
        [fn(t, s) for t, s in zip(df["subtask.fine_instruction"], df["subtask.stage"])],
        index=df.index, dtype="object",
    )


def sadp_frame_texts(df: pd.DataFrame) -> pd.Series:
    """Per episode, replay the SADP switcher and label each frame with the active Pick/Place unit."""
    import numpy as np
    import torch

    from scripts.sadp.audit_dp_sadp_offline import hand_positions
    from scripts.sadp.dp_sadp import DPActionPlanner, SADPSwitcher

    planner = DPActionPlanner(use_dp=False, instruction_mode="action")
    out = pd.Series(index=df.index, dtype="object")
    done = torch.zeros(1, dtype=torch.bool)
    for _, g in df.groupby("episode_index", sort=False):
        objs = list(dict.fromkeys(_LABEL_TO_OBJ[next(lab for lab in _LABEL_TO_OBJ if lab in str(t).lower())]
                                  for t in g["subtask.fine_instruction"]))
        units = [(o, k) for o in objs for k in ("pick", "place")]
        texts = planner.texts(units)
        state = np.stack(g["observation.state"].to_numpy())
        grips, hands = state[:, 7:9].mean(axis=1), hand_positions(state[:, :7])
        sw = SADPSwitcher(planner)
        sw.start([units])
        labels = []
        for grip, hand in zip(grips, hands):
            labels.append(texts[min(sw.envs[0].ptr, len(texts) - 1)])
            sw.update([float(grip)], [hand.tolist()], done)
        if sw.envs[0].ptr < len(units) - 1:
            raise ValueError(f"episode {g['episode_index'].iloc[0]}: SADP replay stopped at unit {sw.envs[0].ptr}")
        out.loc[g.index] = labels
    return out


def training_texts(df: pd.DataFrame, actions: pd.Series, coarse_ratio: float, seed: int, multi: bool = False) -> pd.Series:
    """Per Pick/Place unit, keep the coarse text with probability ``coarse_ratio`` (stable across shards)."""
    if coarse_ratio <= 0.0:
        return actions
    draws: dict[tuple, bool] = {}
    out = []
    units = df["subtask.index"] if multi else [None] * len(df)
    for ep, action, coarse, unit in zip(df["episode_index"], actions, df["subtask.coarse_instruction"], units):
        key = (int(ep), action) if unit is None else (int(ep), action, int(unit))
        if key not in draws:
            tag = f"{seed}-{ep}-{action}" if unit is None else f"{seed}-{ep}-{action}-{int(unit)}"
            draws[key] = random.Random(tag).random() < coarse_ratio
        out.append(str(coarse) if draws[key] else action)
    return pd.Series(out, index=df.index, dtype="object")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="Source LeRobot v3 dataset root.")
    parser.add_argument("--dst", type=Path, required=True, help="Destination dataset root (new).")
    parser.add_argument("--boundaries", choices=("sadp", "fsm"), default="sadp")
    parser.add_argument("--coarse_ratio", type=float, default=0.0, help="Share of Pick/Place units labelled with the coarse task text.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--multi", action="store_true", help="V2 multi-instance dataset (category texts, FSM boundaries).")
    args = parser.parse_args()
    if args.multi and args.boundaries != "fsm":
        raise ValueError("--multi uses FSM stage boundaries; pass --boundaries fsm.")

    if args.dst.exists():
        if not args.overwrite:
            raise FileExistsError(f"Destination already exists: {args.dst} (pass --overwrite)")
        shutil.rmtree(args.dst)
    args.dst.mkdir(parents=True)
    if (args.src / "videos").exists():
        _link_or_copy_tree(args.src / "videos", args.dst / "videos")
    shutil.copytree(args.src / "meta", args.dst / "meta")

    ep_tasks: dict[int, list[str]] = {}
    data_files = sorted((args.src / "data").rglob("*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No parquet files found under {args.src / 'data'}")
    vocab = list(MULTI_SUBTASKS if args.multi else PICK_PLACE_SUBTASKS)
    if args.coarse_ratio > 0.0:
        coarse = sorted({str(t) for pf in data_files for t in pd.read_parquet(pf, columns=["subtask.coarse_instruction"])["subtask.coarse_instruction"].unique()})
        vocab += [t for t in coarse if t not in vocab]
    to_id = {text: i for i, text in enumerate(vocab)}
    counts = dict.fromkeys(vocab, 0)
    for pf in data_files:
        out_pf = args.dst / pf.relative_to(args.src)
        out_pf.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_parquet(pf)
        actions = sadp_frame_texts(df) if args.boundaries == "sadp" else relabel_frame(df, args.multi)
        texts = training_texts(df, actions, args.coarse_ratio, args.seed, args.multi)
        df["subtask.action_instruction"] = actions
        df["task_index"] = texts.map(to_id).astype("int64")
        for ep_id, grp in texts.groupby(df["episode_index"], sort=False):
            ep_tasks[int(ep_id)] = list(dict.fromkeys(grp.tolist()))
        for text, cnt in texts.value_counts().items():
            counts[text] += int(cnt)
        df.to_parquet(out_pf, index=False)

    pd.DataFrame(
        {"task_index": list(range(len(vocab)))},
        index=pd.Index(vocab, name="task"),
    ).to_parquet(args.dst / "meta/tasks.parquet")
    for ep_pf in sorted((args.dst / "meta/episodes").rglob("*.parquet")):
        edf = pd.read_parquet(ep_pf)
        if "tasks" in edf.columns and "episode_index" in edf.columns:
            edf["tasks"] = edf["episode_index"].map(lambda e: ep_tasks.get(int(e), []))
        edf.to_parquet(ep_pf, index=False)
    info_path = args.dst / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["total_tasks"] = len(vocab)
    info.setdefault("features", {})["subtask.action_instruction"] = {"dtype": "string", "shape": [1], "names": None}
    info_path.write_text(json.dumps(info, indent=4))

    total = sum(counts.values())
    print(f"RELABELED {args.src} -> {args.dst} (total_frames={total}, total_tasks={len(vocab)}, "
          f"boundaries={args.boundaries}, coarse_ratio={args.coarse_ratio})")
    for text in vocab:
        print(f"  {counts[text]:6d} frames ({100.0 * counts[text] / max(total, 1):5.1f}%) | {text}")


if __name__ == "__main__":
    main()
