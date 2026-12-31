#!/usr/bin/env python3
"""Create an object-level atomic-subtask LeRobot v3 dataset view from a recorded tableware dataset.

Maps every frame's `subtask.fine_instruction` to one of the 6 canonical object-level
atomic instructions:
  - "Put the black bowl into the green basket."
  - "Put the gray bowl into the green basket."
  - "Put the orange cup into the red basket."
  - "Put the white cup into the red basket."
  - "Put the knife into the white basket."
  - "Put the fork into the white basket."

Videos are hardlinked (or copied if across filesystems) so the view uses minimal disk space
and keeps the original dataset untouched.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import pandas as pd

OBJECT_SUBTASKS = [
    ("black bowl", "Put the black bowl into the green basket."),
    ("gray bowl", "Put the gray bowl into the green basket."),
    ("orange cup", "Put the orange cup into the red basket."),
    ("white cup", "Put the white cup into the red basket."),
    ("knife", "Put the knife into the white basket."),
    ("fork", "Put the fork into the white basket."),
    ("stack black bowl", "Stack the black bowl into the green basket."),
    ("stack gray bowl", "Stack the gray bowl into the green basket."),
]

TASK_TO_ID = {instr: idx for idx, (_, instr) in enumerate(OBJECT_SUBTASKS)}


def fine_to_object_instruction(fine_text: str, *, stack_bowl: bool = False) -> str:
    low = str(fine_text).lower()
    if "black bowl" in low:
        return "Stack the black bowl into the green basket." if stack_bowl else "Put the black bowl into the green basket."
    if "gray bowl" in low:
        return "Stack the gray bowl into the green basket." if stack_bowl else "Put the gray bowl into the green basket."
    for key, instr in OBJECT_SUBTASKS[:6]:
        if key in low:
            return instr
    raise ValueError(f"Could not map fine_instruction to canonical object subtask: {fine_text!r}")


def relabel_episode_subtasks(ep_df: pd.DataFrame) -> pd.Series:
    """Relabel all frames in one episode, upgrading the 2nd+ bowl to `Stack`."""
    out = pd.Series(index=ep_df.index, dtype="object")
    bowls_seen = 0
    for _, grp in ep_df.groupby("subtask.index", sort=False):
        sample_fine = str(grp["subtask.fine_instruction"].iloc[0]).lower()
        is_bowl = ("black bowl" in sample_fine) or ("gray bowl" in sample_fine)
        instr = fine_to_object_instruction(sample_fine, stack_bowl=(is_bowl and bowls_seen >= 1))
        out.loc[grp.index] = instr
        if is_bowl:
            bowls_seen += 1
    return out


def _link_or_copy_tree(src: Path, dst: Path) -> None:
    for root, dirs, files in os.walk(src):
        rel = Path(root).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for name in files:
            s = Path(root) / name
            d = dst / rel / name
            if d.exists():
                d.unlink()
            try:
                os.link(s, d)
            except OSError:
                shutil.copy2(s, d)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True, help="Source LeRobot v3 dataset root.")
    parser.add_argument("--dst", type=Path, required=True, help="Destination dataset root.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.dst.exists():
        if not args.overwrite:
            raise FileExistsError(f"Destination already exists: {args.dst} (pass --overwrite)")
        shutil.rmtree(args.dst)
    args.dst.mkdir(parents=True, exist_ok=True)

    # 1. Hardlink videos/ so zero duplicate video storage is used
    if (args.src / "videos").exists():
        _link_or_copy_tree(args.src / "videos", args.dst / "videos")

    # 2. Copy meta/ then update info.json, tasks.parquet, episodes/*.parquet
    shutil.copytree(args.src / "meta", args.dst / "meta")

    # 3. Relabel data/**/*.parquet frame-by-frame using subtask.fine_instruction
    ep_tasks: dict[int, list[str]] = {}
    counts: dict[str, int] = {instr: 0 for _, instr in OBJECT_SUBTASKS}

    data_files = sorted((args.src / "data").rglob("*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No parquet files found under {args.src / 'data'}")

    for pf in data_files:
        rel = pf.relative_to(args.src)
        out_pf = args.dst / rel
        out_pf.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_parquet(pf)
        if "subtask.fine_instruction" not in df.columns:
            raise KeyError(f"Missing 'subtask.fine_instruction' in {pf}")
        obj_instrs = pd.Series(index=df.index, dtype="object")
        for ep_id, grp in df.groupby("episode_index", sort=False):
            ep_relabeled = relabel_episode_subtasks(grp)
            obj_instrs.loc[grp.index] = ep_relabeled
            ep_tasks[int(ep_id)] = list(dict.fromkeys(ep_relabeled.tolist()))
        df["subtask.object_instruction"] = obj_instrs
        df["task_index"] = obj_instrs.map(TASK_TO_ID).astype("int64")
        for instr, cnt in obj_instrs.value_counts().items():
            counts[instr] += int(cnt)
        df.to_parquet(out_pf, index=False)

    # 4. Write new meta/tasks.parquet
    tasks_df = pd.DataFrame(
        {"task_index": list(range(len(OBJECT_SUBTASKS)))},
        index=pd.Index([instr for _, instr in OBJECT_SUBTASKS], name="task"),
    )
    tasks_df.to_parquet(args.dst / "meta/tasks.parquet")

    # 5. Update meta/episodes/*.parquet `tasks` column
    for ep_pf in sorted((args.dst / "meta/episodes").rglob("*.parquet")):
        edf = pd.read_parquet(ep_pf)
        if "tasks" in edf.columns and "episode_index" in edf.columns:
            edf["tasks"] = edf["episode_index"].map(lambda e: ep_tasks.get(int(e), []))
        edf.to_parquet(ep_pf, index=False)

    # 6. Update meta/info.json
    info_path = args.dst / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["total_tasks"] = len(OBJECT_SUBTASKS)
    if "features" in info and "subtask.object_instruction" not in info["features"]:
        info["features"]["subtask.object_instruction"] = {"dtype": "string", "shape": [1], "names": None}
    info_path.write_text(json.dumps(info, indent=4))

    total = sum(counts.values())
    print(f"RELABELED {args.src} -> {args.dst} (total_frames={total}, total_tasks={len(OBJECT_SUBTASKS)})")
    for _, instr in OBJECT_SUBTASKS:
        c = counts[instr]
        print(f"  {c:6d} frames ({100.0 * c / max(total, 1):5.1f}%) | {instr}")


if __name__ == "__main__":
    main()
