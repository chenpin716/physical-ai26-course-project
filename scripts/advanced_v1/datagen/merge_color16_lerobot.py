"""Losslessly merge multiple LeRobot v3 Color16 datasets and verify parity.

Usage:
    .venv-sim/bin/python scripts/merge_color16_lerobot.py \
        --inputs datasets/local/color16-v1-rand160-v3-full160 datasets/local/color16-v1-dense56 \
        --repo-id local/color16-v1-full216 \
        --output-dir datasets/local/color16-v1-full216
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def _read_info(root: Path) -> dict:
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing meta/info.json in {root}")
    return json.loads(info_path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description="Losslessly merge LeRobot v3 Color16 datasets.")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="Input dataset roots")
    parser.add_argument("--repo-id", type=str, required=True, help="Output repo_id")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh output dataset directory")
    args = parser.parse_args()

    if len(args.inputs) < 2:
        raise ValueError("Provide at least 2 input datasets to merge")
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")

    infos = []
    repo_ids = []
    roots = []
    expected_eps = 0
    expected_frames = 0
    ref_features = None
    ref_fps = None

    for root in args.inputs:
        info = _read_info(root)
        infos.append(info)
        features = list(info["features"].keys())
        fps = info["fps"]
        if ref_features is None:
            ref_features = features
            ref_fps = fps
        else:
            if features != ref_features:
                raise ValueError(f"Feature schema mismatch in {root}: {features} != {ref_features}")
            if fps != ref_fps:
                raise ValueError(f"FPS mismatch in {root}: {fps} != {ref_fps}")
        expected_eps += int(info["total_episodes"])
        expected_frames += int(info["total_frames"])
        repo_ids.append(f"local/{root.name}")
        roots.append(root)
        print(
            f"[INPUT] {root} | episodes={info['total_episodes']} frames={info['total_frames']} fps={fps}",
            flush=True,
        )

    aggregate_datasets(
        repo_ids=repo_ids,
        aggr_repo_id=args.repo_id,
        roots=roots,
        aggr_root=args.output_dir,
    )

    out_info = _read_info(args.output_dir)
    if int(out_info["total_episodes"]) != expected_eps:
        raise RuntimeError(
            f"Merged episodes mismatch: {out_info['total_episodes']} != {expected_eps}"
        )
    if int(out_info["total_frames"]) != expected_frames:
        raise RuntimeError(
            f"Merged frames mismatch: {out_info['total_frames']} != {expected_frames}"
        )
    if list(out_info["features"].keys()) != ref_features:
        raise RuntimeError(
            f"Merged features mismatch: {list(out_info['features'].keys())} != {ref_features}"
        )

    # Quick readback probe across first, middle, and last frames (with PyAV video decoding).
    ds = LeRobotDataset(repo_id=args.repo_id, root=args.output_dir, video_backend="pyav")
    probe_indices = sorted({0, expected_frames // 2, expected_frames - 1})
    for idx in probe_indices:
        sample = ds[idx]
        if sample["observation.images.front"].shape != (3, 480, 640):
            raise RuntimeError(f"Unexpected front frame shape at {idx}: {sample['observation.images.front'].shape}")
        if sample["observation.images.wrist"].shape != (3, 480, 640):
            raise RuntimeError(f"Unexpected wrist frame shape at {idx}: {sample['observation.images.wrist'].shape}")
    print(
        f"[MERGED OK] {args.output_dir} | episodes={expected_eps} frames={expected_frames} "
        f"| verified PyAV readback on frames {probe_indices}",
        flush=True,
    )


if __name__ == "__main__":
    main()
