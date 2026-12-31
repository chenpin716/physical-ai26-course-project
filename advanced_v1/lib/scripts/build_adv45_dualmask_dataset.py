#!/usr/bin/env python3
"""Build LeRobot v3.0 `adv45-v1-dualmask-joint200` from the 200 verified adv45 episodes.

Combines:
  - adv45 45-degree Front RGB (already rendered with pure-RGB Front Dynamic Mask)
  - Wrist RGB painted with the shared pure-RGB hollow Dynamic Mask (`color16.adv45_dual_mask`)
  - Native 8D Joint Position actions (`frames.parquet:action`) & 9D proprioception (`state`)
  - 5 fixed commands (`Pick/Place/Stack the bowl.`, `Pick/Place the cup.`)
  - `subtask.phase` integer IDs for critical-phase loss weighting in `train_pi05_optimized.py`

10 parallel worker processes encode 20 episodes per MP4 chunk (~3-5 min total on i7-12700K),
then verify full `LeRobotDataset` readback and save a visual QA contact sheet.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault("COLOR16_BASKETS", "farther")

REPO_ROOT = Path(os.environ.get("PHYSICALAI_REPO_ROOT", str(Path(__file__).resolve().parents[2])))
ADV_ROOT = Path(__file__).resolve().parents[1]
SCALE_DIRS = [
    str(ADV_ROOT / "env"),
    str(ADV_ROOT / "eval"),
    str(ADV_ROOT / "lib"),
]
for _p in [str(REPO_ROOT), *SCALE_DIRS]:
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)

import av
import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from color16 import adv45_dual_mask as dm
from color16.layout import L

FPS = 30
CHUNK = 50  # Pi0.5 action horizon
TASKS = [
    "Place the bowl.",
    "Pick the bowl.",
    "Place the cup.",
    "Pick the cup.",
    "Stack the bowl.",
]
TASK_TO_IDX = {t: i for i, t in enumerate(TASKS)}


def _open_ffmpeg_writer(out_mp4: Path, width: int = 640, height: int = 480, fps: int = FPS) -> subprocess.Popen:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-g",
        "15",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _iter_rgb_frames(mp4_path: Path):
    with av.open(str(mp4_path)) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def _infer_transfer_levels(revs: list[int], phases: list[str], cmds: list[str], states: np.ndarray) -> dict[int, int]:
    """Recover each transfer's exact pure-RGB scan stack level (0..3) from the collector's close pose."""
    levels: dict[int, int] = {}
    for i, (rev, ph, cmd) in enumerate(zip(revs, phases, cmds)):
        if rev in levels:
            continue
        if ph == "close":
            if "cup" in cmd:
                levels[rev] = 0
            else:
                hxyz, hrot = dm.franka_hand_fk(states[i, :7])
                tip_z = float(hxyz[2] + 0.087 * hrot[2, 2])
                levels[rev] = int(np.clip(round((tip_z - L.TABLE_Z - 0.054) / L.BOWL_STACK_STEP), 0, 3))
    return levels


STATE_NAMES = [
    "panda_joint1.pos", "panda_joint2.pos", "panda_joint3.pos",
    "panda_joint4.pos", "panda_joint5.pos", "panda_joint6.pos",
    "panda_joint7.pos", "panda_finger_joint1.pos", "panda_finger_joint2.pos",
    "target.dx", "target.dy", "target.dz", "target.turn", "target.valid",
]


def valid_lengths(rows: list[dict], frames: int, chunk: int = CHUNK) -> np.ndarray:
    """Correct actions ahead of each frame before a deliberate deviation starts (0 inside one)."""
    out = np.full(frames, chunk, dtype=np.int64)
    for r in rows:
        a, b = int(r["start"]), int(r["end"])
        if not 0 <= a < b <= frames:
            raise ValueError(f"invalid deviation {r}")
        i = np.arange(max(0, a - chunk), a)
        out[i] = np.minimum(out[i], a - i)
        out[a:b] = 0
    return out


def recovery_flags(rows: list[dict], frames: int, window: int = 45) -> np.ndarray:
    """Mark frames immediately following a deliberate non-rest deviation (`[end, end + window)`)."""
    out = np.zeros(frames, dtype=np.int64)
    for r in rows:
        if r.get("kind") == "rest":
            continue
        b = int(r["end"])
        if 0 <= b < frames:
            out[b : min(frames, b + int(window))] = 1
    return out


def keep_normalization(stats: dict, old: dict) -> dict:
    """Warm start: keep the scaling the checkpoint was trained with; new state inputs use new data."""
    out = dict(stats, action=old["action"])
    n = len(old["observation.state"]["q01"])
    new = stats["observation.state"]
    out["observation.state"] = {
        k: (old["observation.state"][k] + new[k][n:]) if k != "count" else new[k] for k in new
    }
    return out


def stack_level(cue) -> int:
    """Bowls already under the one being stacked (1 to 3); 0 for every other command."""
    return int(cue.level) if cue.text == "Stack the bowl." else 0


def _compute_vec_stats(arr: np.ndarray) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    return {
        "min": a.min(axis=0).tolist(),
        "max": a.max(axis=0).tolist(),
        "mean": a.mean(axis=0).tolist(),
        "std": a.std(axis=0).tolist(),
        "count": [int(len(a))],
        "q01": np.quantile(a, 0.01, axis=0).tolist(),
        "q10": np.quantile(a, 0.10, axis=0).tolist(),
        "q50": np.quantile(a, 0.50, axis=0).tolist(),
        "q90": np.quantile(a, 0.90, axis=0).tolist(),
        "q99": np.quantile(a, 0.99, axis=0).tolist(),
    }


def _compute_img_stats(samples: list[np.ndarray], total_frames: int) -> dict:
    # samples: list of (H, W, 3) uint8 arrays -> channel stats in (3, 1, 1) float [0, 1]
    stacked = np.stack(samples, axis=0).astype(np.float32) / 255.0  # (N, H, W, 3)
    flat = stacked.reshape(-1, 3)
    px_count = int(total_frames) * 480 * 640

    def _fmt(v):
        return [[[float(x)]] for x in v]

    return {
        "min": _fmt(flat.min(axis=0)),
        "max": _fmt(flat.max(axis=0)),
        "mean": _fmt(flat.mean(axis=0)),
        "std": _fmt(flat.std(axis=0)),
        "count": [px_count],
        "q01": _fmt(np.quantile(flat, 0.01, axis=0)),
        "q10": _fmt(np.quantile(flat, 0.10, axis=0)),
        "q50": _fmt(np.quantile(flat, 0.50, axis=0)),
        "q90": _fmt(np.quantile(flat, 0.90, axis=0)),
        "q99": _fmt(np.quantile(flat, 0.99, axis=0)),
    }


def _process_chunk(
    chunk_idx: int,
    ep_items: list[tuple[int, dict]],
    rgb_root: Path,
    out_root: Path,
    known_radius: bool = False,
) -> dict:
    """Encode one 20-episode chunk of front.mp4 + dual-masked wrist.mp4 and collect parquet data."""
    cv2.setNumThreads(1)
    from convert import decode

    front_mp4 = out_root / f"videos/observation.images.front/chunk-000/file-{chunk_idx:03d}.mp4"
    wrist_mp4 = out_root / f"videos/observation.images.wrist/chunk-000/file-{chunk_idx:03d}.mp4"
    f_proc = _open_ffmpeg_writer(front_mp4)
    w_proc = _open_ffmpeg_writer(wrist_mp4)
    assert f_proc.stdin is not None and w_proc.stdin is not None

    ep_records = []
    chunk_rows = []
    front_samples = []
    wrist_samples = []
    ts_cursor = 0.0

    try:
        for ep_idx, ver_row in ep_items:
            ep_num = ep_idx + 1
            src_dir = Path(ver_row["source"]["path"])
            rgb_dir = rgb_root / f"{ep_num:03d}"

            fp = pq.read_table(src_dir / "native/frames.parquet")
            gp = pq.read_table(src_dir / "native/guides.parquet")
            states = np.asarray(fp["state"].to_pylist(), dtype=np.float32)
            actions = np.asarray(fp["action"].to_pylist(), dtype=np.float32)
            phases = fp["phase"].to_pylist()
            revs = fp["revision"].to_pylist()
            cmds = fp["command"].to_pylist()
            n_frames = len(states)
            assert n_frames == len(actions) == len(gp), f"ep {ep_num} length mismatch"

            # Build per-transfer pure-RGB stack level and support69 lock offset maps
            lvl_by_rev = _infer_transfer_levels(revs, phases, cmds, states)
            stack_locks: dict[tuple[str, str, int], tuple[int, tuple[int, int]]] = {}
            for st in ver_row.get("stacks") or ():
                if st.get("lock") is not None and st.get("offset") is not None:
                    stack_locks[(st["uid"], st["slot"], int(st["level"]))] = (
                        int(st["lock"]),
                        (int(st["offset"][0]), int(st["offset"][1])),
                    )

            gp_cols = gp.column_names
            gp_py = {k: gp[k].to_pylist() for k in gp_cols}
            tracker = dm.DualMaskTracker(known_radius=known_radius)
            rel_states = np.zeros((n_frames, dm.TARGET_DIM), dtype=np.float32)
            dev = src_dir / "deviation.json"
            dev_rows = json.loads(dev.read_text())["rows"] if dev.exists() else []
            valid = valid_lengths(dev_rows, n_frames)
            recovery = recovery_flags(dev_rows, n_frames)
            last_rev = -1
            ep_f_samples = []
            ep_w_samples = []
            sample_stride = max(1, n_frames // 6)

            f_iter = _iter_rgb_frames(rgb_dir / "front.mp4")
            w_iter = _iter_rgb_frames(rgb_dir / "wrist.mp4")

            for i in range(n_frames):
                f_rgb = next(f_iter)
                w_rgb = next(w_iter)
                rev = int(revs[i])
                if rev != last_rev:
                    tracker.reset()
                    last_rev = rev

                tag = {k: gp_py[k][i] for k in gp_cols}
                g = decode(tag)
                if g.cue.text != cmds[i]:
                    raise ValueError(f"ep {ep_num} frame {i}: command mismatch {g.cue.text} != {cmds[i]}")

                # Apply exact support69 offset once locked during Stack the bowl.
                sup_off = None
                if g.cue.text == "Stack the bowl.":
                    lk = stack_locks.get((g.cue.uid, g.cue.slot, int(g.cue.level)))
                    if lk is not None and i >= lk[0]:
                        sup_off = lk[1]

                w_masked = tracker.paint_wrist(
                    w_rgb,
                    states[i, :7],
                    g,
                    known_level=lvl_by_rev.get(rev, 0),
                    support_offset_px=sup_off,
                )

                f_proc.stdin.write(f_rgb.tobytes())
                w_proc.stdin.write(w_masked.tobytes())

                tracker.track(states[i, :7], g)
                rel_states[i] = tracker.target_state(states[i, :7], g, support_offset_px=sup_off)

                if i % sample_stride == 0:
                    ep_f_samples.append(f_rgb[::8, ::8].copy())
                    ep_w_samples.append(w_masked[::8, ::8].copy())

                chunk_rows.append(
                    (
                        ep_idx,
                        i,
                        float(i) / float(FPS),
                        TASK_TO_IDX[cmds[i]],
                        dm.PHASE_TO_ID.get(phases[i], 0),
                        stack_level(g.cue),
                    )
                )

            from_ts = ts_cursor
            to_ts = ts_cursor + float(n_frames) / float(FPS)
            ts_cursor = to_ts

            ep_tasks = sorted(set(cmds))
            ep_records.append(
                dict(
                    episode_index=ep_idx,
                    tasks=ep_tasks,
                    length=n_frames,
                    video_file_index=chunk_idx,
                    from_timestamp=from_ts,
                    to_timestamp=to_ts,
                    states=np.concatenate((states, rel_states), axis=1),
                    valid=valid,
                    recovery=recovery,
                    actions=actions,
                    f_stats=_compute_img_stats(ep_f_samples, n_frames),
                    w_stats=_compute_img_stats(ep_w_samples, n_frames),
                )
            )
            front_samples.extend(ep_f_samples[:2])
            wrist_samples.extend(ep_w_samples[:2])
    finally:
        f_proc.stdin.close()
        w_proc.stdin.close()
        rc_f = f_proc.wait()
        rc_w = w_proc.wait()
        if rc_f != 0 or rc_w != 0:
            raise RuntimeError(f"ffmpeg failed on chunk {chunk_idx}: front={rc_f} wrist={rc_w}")

    return dict(
        chunk_idx=chunk_idx,
        ep_records=ep_records,
        chunk_rows=chunk_rows,
        front_samples=front_samples,
        wrist_samples=wrist_samples,
    )


def _merge_stats_from_arrays(all_states, all_actions, all_ts, all_fi, all_ei, all_idx, all_ti, all_ph, f_samples, w_samples, total_frames):
    return {
        "action": _compute_vec_stats(all_actions),
        "observation.state": _compute_vec_stats(all_states),
        "subtask.phase": _compute_vec_stats(all_ph),
        "timestamp": _compute_vec_stats(all_ts),
        "frame_index": _compute_vec_stats(all_fi),
        "episode_index": _compute_vec_stats(all_ei),
        "index": _compute_vec_stats(all_idx),
        "task_index": _compute_vec_stats(all_ti),
        "observation.images.front": _compute_img_stats(f_samples, total_frames),
        "observation.images.wrist": _compute_img_stats(w_samples, total_frames),
    }


def _flatten_ep_stats(prefix: str, st: dict, row: dict) -> None:
    for k, v in st.items():
        row[f"stats/{prefix}/{k}"] = v


def build_dataset(ver_path: Path, rgb_root: Path, out_root: Path, workers: int, chunk_eps: int, keep_stats: Path | None = None, known_radius: bool = False) -> None:
    t0 = time.monotonic()
    ver = json.loads(ver_path.read_text())
    n_eps = len(ver)
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Split into chunks of `chunk_eps` episodes each
    chunks: list[tuple[int, list[tuple[int, dict]]]] = []
    for c_idx in range(0, n_eps, chunk_eps):
        chunk_id = c_idx // chunk_eps
        items = [(ep_i, ver[ep_i]) for ep_i in range(c_idx, min(n_eps, c_idx + chunk_eps))]
        chunks.append((chunk_id, items))

    print(f"[Build] Converting {n_eps} adv45 episodes in {len(chunks)} chunks using {workers} workers -> {out_root}", flush=True)
    results_by_chunk: dict[int, dict] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(_process_chunk, cid, items, rgb_root, out_root, known_radius): cid
            for cid, items in chunks
        }
        for fut in as_completed(futs):
            cid = futs[fut]
            res = fut.result()
            results_by_chunk[cid] = res
            print(
                f"  chunk {cid:02d}/{len(chunks)-1:02d} done ({len(res['ep_records'])} eps, elapsed={time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    # Assemble global data parquet & episode metadata in exact episode order 0..n_eps-1
    all_states_list = []
    all_actions_list = []
    valid_list = []
    recovery_list = []
    ep_idx_col = []
    frame_idx_col = []
    ts_col = []
    task_idx_col = []
    phase_col = []
    level_col = []
    f_samples_all = []
    w_samples_all = []
    ep_meta_rows = []
    global_cursor = 0

    for cid in range(len(chunks)):
        res = results_by_chunk[cid]
        f_samples_all.extend(res["front_samples"])
        w_samples_all.extend(res["wrist_samples"])
        for ep_i, fi, ts, ti, ph, lv in res["chunk_rows"]:
            ep_idx_col.append(ep_i)
            frame_idx_col.append(fi)
            ts_col.append(ts)
            task_idx_col.append(ti)
            phase_col.append(ph)
            level_col.append(lv)
        for rec in res["ep_records"]:
            n_f = int(rec["length"])
            ds_from = global_cursor
            ds_to = global_cursor + n_f
            global_cursor = ds_to
            st_arr = rec["states"]
            ac_arr = rec["actions"]
            all_states_list.append(st_arr)
            all_actions_list.append(ac_arr)
            valid_list.append(rec["valid"])
            recovery_list.append(rec["recovery"])

            # Build per-episode metadata row matching LeRobot v3.0 schema
            fi_arr = np.arange(n_f, dtype=np.int64)
            ts_arr = fi_arr.astype(np.float32) / float(FPS)
            ei_arr = np.full(n_f, rec["episode_index"], dtype=np.int64)
            gi_arr = np.arange(ds_from, ds_to, dtype=np.int64)
            ti_arr = np.array(task_idx_col[ds_from:ds_to], dtype=np.int64)
            ph_arr = np.array(phase_col[ds_from:ds_to], dtype=np.int64)

            row = {
                "episode_index": int(rec["episode_index"]),
                "tasks": rec["tasks"],
                "length": n_f,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": ds_from,
                "dataset_to_index": ds_to,
                "videos/observation.images.front/chunk_index": 0,
                "videos/observation.images.front/file_index": int(rec["video_file_index"]),
                "videos/observation.images.front/from_timestamp": float(rec["from_timestamp"]),
                "videos/observation.images.front/to_timestamp": float(rec["to_timestamp"]),
                "videos/observation.images.wrist/chunk_index": 0,
                "videos/observation.images.wrist/file_index": int(rec["video_file_index"]),
                "videos/observation.images.wrist/from_timestamp": float(rec["from_timestamp"]),
                "videos/observation.images.wrist/to_timestamp": float(rec["to_timestamp"]),
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
            }
            _flatten_ep_stats("action", _compute_vec_stats(ac_arr), row)
            _flatten_ep_stats("observation.state", _compute_vec_stats(st_arr), row)
            _flatten_ep_stats("subtask.phase", _compute_vec_stats(ph_arr), row)
            _flatten_ep_stats("timestamp", _compute_vec_stats(ts_arr), row)
            _flatten_ep_stats("frame_index", _compute_vec_stats(fi_arr), row)
            _flatten_ep_stats("episode_index", _compute_vec_stats(ei_arr), row)
            _flatten_ep_stats("index", _compute_vec_stats(gi_arr), row)
            _flatten_ep_stats("task_index", _compute_vec_stats(ti_arr), row)
            _flatten_ep_stats("observation.images.front", rec["f_stats"], row)
            _flatten_ep_stats("observation.images.wrist", rec["w_stats"], row)
            ep_meta_rows.append(row)

    total_frames = global_cursor
    all_states = np.concatenate(all_states_list, axis=0)
    all_actions = np.concatenate(all_actions_list, axis=0)
    all_ts = np.asarray(ts_col, dtype=np.float32)
    all_fi = np.asarray(frame_idx_col, dtype=np.int64)
    all_ei = np.asarray(ep_idx_col, dtype=np.int64)
    all_idx = np.arange(total_frames, dtype=np.int64)
    all_ti = np.asarray(task_idx_col, dtype=np.int64)
    all_ph = np.asarray(phase_col, dtype=np.int64)

    # Write data/chunk-000/file-000.parquet
    data_dir = out_root / "data/chunk-000"
    data_dir.mkdir(parents=True, exist_ok=True)
    data_df = pd.DataFrame(
        {
            "action": list(all_actions),
            "observation.state": list(all_states),
            "subtask.phase": all_ph,
            "subtask.valid": np.concatenate(valid_list),
            "subtask.level": np.asarray(level_col, dtype=np.int64),
            "subtask.recovery": np.concatenate(recovery_list),
            "timestamp": all_ts,
            "frame_index": all_fi,
            "episode_index": all_ei,
            "index": all_idx,
            "task_index": all_ti,
        }
    )
    data_df.to_parquet(data_dir / "file-000.parquet", index=False)

    # Write meta/tasks.parquet
    meta_dir = out_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    tasks_df = pd.DataFrame({"task_index": list(range(len(TASKS)))}, index=TASKS)
    tasks_df.to_parquet(meta_dir / "tasks.parquet")

    # Write meta/episodes/chunk-000/file-000.parquet
    ep_meta_dir = meta_dir / "episodes/chunk-000"
    ep_meta_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ep_meta_rows).to_parquet(ep_meta_dir / "file-000.parquet", index=False)

    # Write meta/stats.json
    stats = _merge_stats_from_arrays(
        all_states, all_actions, all_ts, all_fi, all_ei, all_idx, all_ti, all_ph,
        f_samples_all, w_samples_all, total_frames,
    )
    if keep_stats is not None:
        stats = keep_normalization(stats, json.loads(keep_stats.read_text()))
    (meta_dir / "stats.json").write_text(json.dumps(stats, indent=4))

    # Write meta/info.json (exact LeRobot v3.0 spec)
    video_info = {
        "video.height": 480,
        "video.width": 640,
        "video.codec": "h264",
        "video.pix_fmt": "yuv420p",
        "video.is_depth_map": False,
        "video.fps": FPS,
        "video.channels": 3,
        "has_audio": False,
    }
    info = {
        "codebase_version": "v3.0",
        "robot_type": "franka_panda",
        "total_episodes": n_eps,
        "total_frames": total_frames,
        "total_tasks": len(TASKS),
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "fps": FPS,
        "splits": {"train": f"0:{n_eps}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "action": {"dtype": "float32", "shape": [8], "names": [f"dim_{k}" for k in range(8)]},
            "observation.state": {
                "dtype": "float32",
                "shape": [len(STATE_NAMES)],
                "names": STATE_NAMES,
            },
            "subtask.phase": {"dtype": "int64", "shape": [1], "names": None},
            "subtask.valid": {"dtype": "int64", "shape": [1], "names": None},
            "subtask.level": {"dtype": "int64", "shape": [1], "names": None},
            "subtask.recovery": {"dtype": "int64", "shape": [1], "names": None},
            "observation.images.front": {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"], "info": video_info},
            "observation.images.wrist": {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"], "info": video_info},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=4))
    print(f"[Build] Finished {n_eps} eps / {total_frames} frames in {time.monotonic()-t0:.1f}s!", flush=True)


def verify_lerobot_readback(out_root: Path, qa_png: Path) -> None:
    """Verify native LeRobotDataset v3.0 readback and render visual QA contact sheet."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(
        repo_id="local/adv45-v1-dualmask-joint200",
        root=str(out_root),
        video_backend="pyav",
    )
    print(f"[Verify] LeRobotDataset loaded: num_episodes={ds.num_episodes}, num_frames={ds.num_frames}, fps={ds.fps}", flush=True)
    # Sample across early, middle, and late chunks (including stacked bowls & cups)
    probe_indices = [70, 95, 195, 4500, 100000, 250000, 400000]
    probe_indices = [i for i in probe_indices if i < len(ds)]
    strips = []
    for idx in probe_indices:
        item = ds[idx]
        f = (item["observation.images.front"].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        w = (item["observation.images.wrist"].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        assert f.shape == (480, 640, 3) and w.shape == (480, 640, 3)
        assert item["action"].shape == (8,) and item["observation.state"].shape == (len(STATE_NAMES),)
        pair = np.ascontiguousarray(np.hstack([f, w]))
        label = f"idx={idx} ep={int(item['episode_index'])} ph={int(item['subtask.phase'])} task={item['task']}"
        cv2.putText(pair, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 0), 2, cv2.LINE_AA)
        strips.append(pair)
    qa_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(qa_png), np.vstack(strips)[:, :, ::-1])
    print(f"[Verify] Readback PASSED ({len(probe_indices)} samples across chunks), QA image -> {qa_png}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--keep-stats", type=Path, help="stats.json of the dataset the warm-start checkpoint used")
    p.add_argument("--verification", type=Path, default=Path("/mnt/data2tb/adv45-v1-tcp-r2/verification.json"))
    p.add_argument("--rgb-root", type=Path, default=Path("/mnt/data2tb/adv45-v1-tcp-r2/rgb"))
    p.add_argument("--out", type=Path, default=Path("/mnt/nvme2/work/datasets/adv45-v1-dualmask-joint200"))
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--chunk-eps", type=int, default=20)
    p.add_argument("--qa-png", type=Path, default=Path("/mnt/nvme2/work/datasets/adv45-v1-dualmask-joint200_qa.png"))
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--known-radius", action="store_true", help="Use analytical known-radius held-object localization in DualMaskTracker")
    args = p.parse_args()

    if not args.verify_only:
        build_dataset(args.verification, args.rgb_root, args.out, args.workers, args.chunk_eps, args.keep_stats, known_radius=bool(args.known_radius))
    verify_lerobot_readback(args.out, args.qa_png)


if __name__ == "__main__":
    main()
