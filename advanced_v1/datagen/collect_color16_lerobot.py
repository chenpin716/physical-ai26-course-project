"""Streaming Color16 V1 collector + pure-RGB Target Mask overlay + LeRobot v3 exporter.

Workflow per episode:
  1. Simulate 1 episode via persistent `.venv-sim` worker (or read existing dir in --offline-dirs mode).
  2. Independently verify physics, tolerances, cup drift, bowl stacking, and raw capture (`check_probe`, `audit_raw`, `pilot_review`).
  3. Apply pure-RGB Target Masking across every frame using the shared `color16.controller.frame` / `PickPrompt` / `Samples` contract:
       - Pick intervals: pure-RGB `LightingRims` at interval start (reject episode if initial RGB miss!),
         current-frame `confirm_patch` + `LightingRims` fallback while visible, and clean unmodified RGB (`occluded=True`) once occluded/lifted.
       - Place intervals: fixed `destination(cue, approach=True)`.
       - Stack intervals: confirmed `stack_waypoint(episode)`.
     Verify every frame & interval via `Samples.verify(intervals)`.
  4. Append frames into LeRobot v3 dataset (H.264 MP4 + parquet, fps=30, 5 fixed SADP tasks).
  5. Save compact QA contact sheet of the actual exported masked front frames, record progress,
     and immediately delete temporary raw `.bin` directory so peak temp disk stays < 7 GB.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from queue import Queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(os.environ.get("PHYSICALAI_REPO_ROOT", str(Path(__file__).resolve().parents[2])))
COLLECT_DIR = Path(os.environ.get("COLOR16_COLLECT_DIR", str(Path(__file__).resolve().parents[1] / "lib")))
VISION_DIR = COLLECT_DIR / "vision"
for p in (str(Path(__file__).resolve().parents[1] / "env"), str(REPO_ROOT), str(COLLECT_DIR), str(VISION_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ["COLOR16_BASKETS"] = "farther"

from color16.closed_loop import make_robust_detector
from color16.controller import Episode, Item
from color16.layout import BASKET_PROFILE, L
from color16.raw_episode import read as read_raw
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from audit_raw import audit as audit_raw
from approach_quality import assess as assess_approach
from check_multi_rim import calibrated
from check_probe import check as check_probe
from dense_rims import LightingRims
from color16.transfer_screen import demonstrated_mask
from pilot_review import review as pilot_review
from placement import destination
from release_summary import summarize as summarize_release
from stack_waypoint import stack_waypoint
from pick_visibility import PickVisibility
from training_frame import Samples

WORKER_READY_TAG = "__COLOR16_WORKER_READY__"
WORKER_RESULT_TAG = "__COLOR16_WORKER_RESULT__:"

LEROBOT_FEATURES = {
    "action": {
        "dtype": "float32",
        "shape": (8,),
        "names": [f"dim_{i}" for i in range(8)],
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (9,),
        "names": [
            "panda_joint1.pos",
            "panda_joint2.pos",
            "panda_joint3.pos",
            "panda_joint4.pos",
            "panda_joint5.pos",
            "panda_joint6.pos",
            "panda_joint7.pos",
            "panda_finger_joint1.pos",
            "panda_finger_joint2.pos",
        ],
    },
    "observation.images.front": {
        "dtype": "video",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channels"],
    },
    "observation.images.wrist": {
        "dtype": "video",
        "shape": (480, 640, 3),
        "names": ["height", "width", "channels"],
    },
}


def verify_and_mask_episode(ep_dir: Path, base_detector, qa_jpg_path: Path | None = None):
    """Independently verify physics/capture and build pure-RGB masked LeRobot frames.

    Returns (frames, stats) on success, or raises ValueError on any verification failure.
    """
    if BASKET_PROFILE != "farther":
        raise ValueError(f"Expected basket_profile=farther, got {BASKET_PROFILE}")

    # 1. Independent physics, release, transfer, and raw capture verification.
    if not (ep_dir / "release_summary.json").exists():
        (ep_dir / "release_summary.json").write_text(
            json.dumps(summarize_release(ep_dir), indent=2, allow_nan=False)
        )
    report = pilot_review(ep_dir)
    if not report.get("ready_for_masks"):
        failed = [c for c in report["bowls"]["checked"]
                  if c["xy_mm"] >= 13 or c["height_error_mm"] >= 15]
        raise ValueError(
            f"episode failed pilot_review: bowl_issues={report['bowls'].get('issues')} "
            f"outside_mm={failed} motion_err={report['motion'].get('error')} capture_err={report['capture'].get('error')}"
        )
    raw_audit = report["capture"]

    header = json.loads((ep_dir / "initial.json").read_text())
    if header.get("basket_profile") != "farther":
        raise ValueError("basket_profile mismatch")
    steps = report["capture"]["steps"]
    raw = read_raw(ep_dir / "raw", steps)
    intervals = report["motion"]["intervals"]
    poses_by_step = {
        r["step"]: r["poses"]
        for r in map(json.loads, (ep_dir / "transitions.jsonl").read_text().splitlines())
    }

    # 2. Reconstruct exact Episode state machine & Samples verifier (train/infer parity).
    items = [
        Item(uid, uid.split("_")[0], x, y, round((z - L.TABLE_Z) / L.BOWL_STACK_STEP))
        for uid, (x, y, z, _) in header["source"].items()
    ]
    ep = Episode(
        items,
        **{
            k: header[k]
            for k in (
                "outer_white_first",
                "space_white_pair",
                "white_rightward",
                "full_row_outward",
                "orange_row_outward",
            )
        },
        travel_weight=header.get("travel_weight", 0.0),
    )
    samples = Samples(ep)
    frames = []
    qa_tiles = []
    pick_visibility = []
    status_counts = Counter()
    task_counts = Counter()


    for seg_i, seg in enumerate(intervals):
        cue = ep.cue()
        if cue is None or (cue.uid, cue.text, cue.target) != (seg["uid"], seg["text"], seg["target"]):
            raise ValueError(f"Episode/interval mismatch at start={seg['start']}")
        start, stop = int(seg["start"]), int(seg["stop"])

        if not ep.held:
            # --- PICK INTERVAL: pure-RGB acquisition at start, current-frame RGB verification thereafter ---
            color = cue.uid.split("_")[0]
            place = intervals[seg_i + 1]
            if place["uid"] != cue.uid or place["start"] != stop:
                raise ValueError("unpaired pick and place")
            start_rgb = raw["front"][start]
            anchor_mask = demonstrated_mask(base_detector, raw["front"], cue.uid, cue.text,
                                            start, stop, place["stop"], poses_by_step[start][cue.target])
            tracker = PickVisibility(base_detector, color, start_rgb, anchor_mask)
            marked = []
            for t in range(start, stop):
                rgb = raw["front"][t]
                obs = {k: raw[k][t] for k in ("front", "wrist", "joint_pos")}
                act = raw["action"][t]
                cur_mask = anchor_mask if t == start else tracker.current(rgb, t - start)
                marked.append(cur_mask is not None)
                if cur_mask is not None:
                    sample = samples.before_step(t, obs, act, {cue.target: cur_mask}, occluded=False)
                    status_counts["pick_marked"] += 1
                else:
                    sample = samples.before_step(t, obs, act, {}, occluded=True)
                    status_counts["pick_occluded"] += 1
                frames.append(sample)
                task_counts[sample["task"]] += 1
                if t == start and qa_jpg_path is not None:
                    tile = sample["observation.images.front"].copy()
                    cv2.putText(tile, f"{t} {cue.text} {cue.target}", (94, 172), 0, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
                    qa_tiles.append(tile[151:338, 88:552])
            holes = sum(a and not b and c for a, b, c in zip(marked, marked[1:], marked[2:]))
            pick_visibility.append(dict(uid=cue.uid, start=start, frames=len(marked),
                                        marked=sum(marked), single_frame_gaps=holes))
            ep.confirm_pick(cue.uid)
        else:
            # --- PLACE or STACK INTERVAL: exact train/infer parity waypoint ---
            dest_mask = stack_waypoint(ep) if cue.level else destination(cue, approach=True)
            tag = "stack_marked" if cue.level else "place_marked"
            for t in range(start, stop):
                obs = {k: raw[k][t] for k in ("front", "wrist", "joint_pos")}
                act = raw["action"][t]
                sample = samples.before_step(t, obs, act, {cue.target: dest_mask}, occluded=False)
                frames.append(sample)
                status_counts[tag] += 1
                task_counts[sample["task"]] += 1
                if t == start and qa_jpg_path is not None:
                    tile = sample["observation.images.front"].copy()
                    cv2.putText(tile, f"{t} {cue.text} {cue.target}", (94, 172), 0, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
                    qa_tiles.append(tile[151:338, 88:552])
            ep.confirm_place(cue.uid, cue.slot, cue.level, True)

    samples.verify(intervals)
    if len(frames) != steps:
        raise ValueError(f"Frame count mismatch: {len(frames)} != {steps}")

    if qa_jpg_path is not None and qa_tiles:
        qa_jpg_path.parent.mkdir(parents=True, exist_ok=True)
        if len(qa_tiles) % 2:
            qa_tiles.append(np.zeros_like(qa_tiles[0]))
        sheet = np.vstack([np.hstack(qa_tiles[i : i + 2]) for i in range(0, len(qa_tiles), 2)])
        assert cv2.imwrite(str(qa_jpg_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    stats = dict(
        steps=steps,
        matched_snapshots=raw_audit["matched_snapshots"],
        intervals=len(intervals),
        pick_visibility=pick_visibility,
        status_counts=dict(status_counts),
        task_counts=dict(task_counts),
    )
    return frames, stats


class PersistentSimWorker:
    def __init__(self, log_path: Path, *, screen_transfers=False):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self.log_path.open("w")
        env = os.environ.copy()
        env["COLOR16_BASKETS"] = "farther"
        env["PYTHONPATH"] = f"{REPO_ROOT}:{VISION_DIR}:{env.get('PYTHONPATH', '')}"
        screen_arg = " --screen-transfers" if screen_transfers else ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["ACCEPT_EULA"] = "Y"
        env["OMNI_KIT_ACCEPT_EULA"] = "YES"
        env["PRIVACY_CONSENT"] = "N"
        env["TQDM_DISABLE"] = "1"
        cmd = [
            "bash",
            "-c",
            (
                'source scripts/sim_env.sh >&2 && '
                'export COLOR16_BASKETS=farther PYTHONPATH="$PWD:${PYTHONPATH:-}" '
                'PYTHONDONTWRITEBYTECODE=1 ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=N && '
                f'exec python -B scripts/color16_sim_worker.py --headless --enable_cameras --device cuda --ready-tag {WORKER_READY_TAG}{screen_arg}'
            ),
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log_file,
            text=True,
            bufsize=1,
        )
        # Wait for worker ready tag.
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                raise RuntimeError(f"Sim worker died during startup (rc={rc}); check {log_path}")
            self._log_file.write(line)
            self._log_file.flush()
            if WORKER_READY_TAG in line:
                break

    def precheck_episode(self, counts, seed, columns, travel_weight, output_dir: Path) -> dict:
        req = dict(cmd="precheck", counts=counts, seed=seed, columns=columns, travel_weight=travel_weight, output=str(output_dir))
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                raise RuntimeError(f"Sim worker died during precheck (rc={rc}); check {self.log_path}")
            if line.startswith(WORKER_RESULT_TAG):
                return json.loads(line[len(WORKER_RESULT_TAG) :])
            self._log_file.write(line)
            self._log_file.flush()

    def run_episode(self, counts, seed, columns, output_dir: Path, *, travel_weight: float = 0.22) -> dict:
        req = dict(cmd="run", counts=counts, seed=seed, columns=columns, travel_weight=travel_weight, output=str(output_dir))
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                raise RuntimeError(f"Sim worker died mid-episode (rc={rc}); check {self.log_path}")
            if line.startswith(WORKER_RESULT_TAG):
                return json.loads(line[len(WORKER_RESULT_TAG) :])
            self._log_file.write(line)
            self._log_file.flush()

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=15)
        except Exception:
            self.proc.kill()
        finally:
            self._log_file.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True, help="e.g. local/color16-v1-pilot4")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--screen-transfers", action="store_true", help="Reject irreversible transfer failures at phase boundaries")
    parser.add_argument("--quota", type=Path, default=COLLECT_DIR / "collection_quota_v2_rand160.json")
    parser.add_argument("--indices", type=str, default=None, help="Comma-separated quota indices, e.g. 0,32,64,136")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--max-retries", type=int, default=10)
    parser.add_argument("--travel-weight", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=1, help="Parallel single-env IsaacSim workers sharing the GPU")
    parser.add_argument("--worker-stagger-s", type=float, default=5.0, help="Delay between launching parallel IsaacSim workers")
    parser.add_argument("--staging-dir", type=Path, default=REPO_ROOT / "outputs" / "staging_color16")
    parser.add_argument("--vcodec", default="h264")
    parser.add_argument("--keep-temp", action="store_true")
    parser.add_argument("--offline-dirs", nargs="+", type=Path, default=None,
                        help="Pure-CPU export test using already-verified episode directories (no IsaacSim).")
    parser.add_argument("--audit-first-32", action="store_true",
                        help="Decode the first 32 single-object quota episodes before continuing.")
    args = parser.parse_args()

    if args.num_workers < 1:
        raise ValueError("--num-workers must be >= 1")
    if args.num_workers > 1:
        cv2.setNumThreads(4)
    try:
        import av

        av.logging.set_level(av.logging.CRITICAL)
    except Exception:
        pass

    # Convert SIGTERM into KeyboardInterrupt so finally: always runs ds.finalize() and closes sim workers cleanly.
    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, _handle_sigterm)

    if args.dataset_root.exists():
        raise FileExistsError(f"dataset-root already exists: {args.dataset_root} (use a fresh path)")

    qa_dir = args.dataset_root.parent / f"{args.dataset_root.name}_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    progress_path = qa_dir / "progress.json"

    base_detector = make_robust_detector()

    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=30,
        features=LEROBOT_FEATURES,
        root=args.dataset_root,
        robot_type="franka_panda",
        use_videos=True,
        batch_encoding_size=1,
        vcodec=args.vcodec,
        metadata_buffer_size=1,
        streaming_encoding=True,
        encoder_threads=4,
    )

    records = []
    t_all = time.time()

    if args.offline_dirs:
        for ep_num, ep_dir in enumerate(args.offline_dirs):
            t0 = time.time()
            qa_jpg = qa_dir / f"ep_{ep_num:04d}_{ep_dir.name}.jpg"
            frames, stats = verify_and_mask_episode(ep_dir, base_detector, qa_jpg_path=qa_jpg)
            for f in frames:
                ds.add_frame(f)
            ds.save_episode()
            dt = time.time() - t0
            rec = dict(ep=ep_num, source=str(ep_dir), elapsed_s=round(dt, 1), **stats)
            records.append(rec)
            progress_path.write_text(json.dumps(records, indent=2) + "\n")
            print(f"[OFFLINE {ep_num+1}/{len(args.offline_dirs)}] {ep_dir.name}: {stats['steps']} frames in {dt:.1f}s | {stats['status_counts']}", flush=True)
    else:
        quota = json.loads(args.quota.read_text())
        episodes = quota["episodes"]
        if args.indices:
            selected = [episodes[int(i)] for i in args.indices.split(",")]
        else:
            selected = episodes[args.start : args.end]
        args.staging_dir.mkdir(parents=True, exist_ok=True)
        if args.num_workers > 1:
            if args.audit_first_32:
                raise ValueError("--audit-first-32 is only supported with --num-workers 1")
            from color16.layout import column_options

            task_q: Queue = Queue()
            for seq_i, ep_spec in enumerate(selected):
                task_q.put((seq_i, ep_spec))

            ds_lock = threading.Lock()
            print_lock = threading.Lock()
            ram_sem = threading.Semaphore(min(2, args.num_workers))
            stop_event = threading.Event()
            errors: list[Exception] = []

            def _log(msg: str) -> None:
                with print_lock:
                    print(msg, flush=True)

            def _worker_loop(w_id: int) -> None:
                if w_id > 0 and args.worker_stagger_s > 0:
                    time.sleep(w_id * args.worker_stagger_s)
                if stop_event.is_set():
                    return
                w_log = args.staging_dir / f"sim_worker_{w_id}.log"
                worker = None
                try:
                    local_det = make_robust_detector()
                    worker = PersistentSimWorker(w_log, screen_transfers=args.screen_transfers)
                    _log(f"[W{w_id}] IsaacSim worker ready")
                    while not stop_event.is_set():
                        try:
                            seq_i, ep_spec = task_q.get_nowait()
                        except Exception:
                            break
                        q_idx = ep_spec["index"]
                        counts = ep_spec["counts"]
                        columns = ep_spec["columns"]
                        base_seed = ep_spec["seed"]
                        t0 = time.time()
                        last_err = None
                        alt_cols = [list(map(list, opt)) for opt in column_options(*counts) if len(opt) <= 4]
                        golden = ep_spec.get("golden_candidates") or []
                        golden_seeds = {int(g["seed"]) for g in golden}
                        plan_tries: list[tuple[int, list]] = [
                            (int(g["seed"]), g["columns"]) for g in golden
                        ]
                        for k_fb in range(args.max_retries):
                            fb_seed = base_seed + k_fb * 13
                            if fb_seed in golden_seeds:
                                continue
                            fb_cols = columns if k_fb < 5 or not alt_cols else alt_cols[(q_idx + k_fb) % len(alt_cols)]
                            plan_tries.append((fb_seed, fb_cols))
                        try:
                            attempts = plan_tries[: max(args.max_retries, len(golden) + 6)]
                            for attempt, (seed, cur_columns) in enumerate(attempts):
                                if stop_event.is_set():
                                    return
                                pre_dir = args.staging_dir / f"w{w_id}_pre_q{q_idx:04d}_s{seed}"
                                if pre_dir.exists():
                                    shutil.rmtree(pre_dir)
                                pre_res = worker.precheck_episode(counts, seed, cur_columns, args.travel_weight, pre_dir)
                                if pre_res.get("ok"):
                                    pre_bgr = cv2.imread(pre_res["precheck_png"])
                                    pre_rgb = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2RGB)
                                    color0 = pre_res["target"].split("_")[0]
                                    visible = any(o.color == color0 for o in local_det.candidates(pre_rgb))
                                    shutil.rmtree(pre_dir, ignore_errors=True)
                                    if not visible:
                                        last_err = f"fast-fail step=0 RGB miss color={color0}"
                                        _log(f"  [W{w_id} fast-fail {attempt+1}/{len(attempts)}] q{q_idx:04d} s={seed}: {last_err}")
                                        continue
                                else:
                                    shutil.rmtree(pre_dir, ignore_errors=True)

                                tmp_dir = args.staging_dir / f"w{w_id}_q{q_idx:04d}_s{seed}_try{attempt}"
                                if tmp_dir.exists():
                                    shutil.rmtree(tmp_dir)
                                sim_res = worker.run_episode(counts, seed, cur_columns, tmp_dir, travel_weight=args.travel_weight)
                                if not sim_res.get("ok"):
                                    diag_info = ""
                                    diag_p = tmp_dir / "diagnostic.json"
                                    if diag_p.exists():
                                        try:
                                            dj = json.loads(diag_p.read_text())
                                            tr_lines = (tmp_dir / "transitions.jsonl").read_text().strip().splitlines()
                                            last_tr = json.loads(tr_lines[-1]) if tr_lines else {}
                                            diag_info = (
                                                f" | step={dj.get('steps')} fail_ph={dj.get('failure_phase')} "
                                                f"err={dj.get('failure_error')} last={last_tr.get('uid')}->{last_tr.get('target')}(ph{last_tr.get('phase')}) "
                                                f"retries={len(dj.get('retry_events') or [])}"
                                            )
                                        except Exception:
                                            pass
                                    last_err = f"sim: {sim_res.get('error')}{diag_info}"
                                    if not args.keep_temp and tmp_dir.exists():
                                        shutil.rmtree(tmp_dir)
                                    _log(f"  [W{w_id} retry {attempt+1}/{len(attempts)}] q{q_idx:04d} s={seed} failed: {last_err}")
                                    continue

                                frames = None
                                with ram_sem:
                                    try:
                                        quality = assess_approach(tmp_dir)
                                        if quality["flags"]:
                                            raise ValueError(f"approach quality: {quality['flags']}")
                                        qa_jpg = qa_dir / f"ep_q{q_idx:04d}_s{seed}.jpg"
                                        frames, stats = verify_and_mask_episode(tmp_dir, local_det, qa_jpg_path=qa_jpg)
                                        dt_sim_mask = time.time() - t0
                                    except Exception as exc:
                                        last_err = f"verify/mask: {exc}"
                                        _log(f"  [W{w_id} retry {attempt+1}/{len(attempts)}] q{q_idx:04d} s={seed} rejected: {last_err}")
                                        if not args.keep_temp and tmp_dir.exists():
                                            shutil.rmtree(tmp_dir)
                                        continue
                                    with ds_lock:
                                        t_enc = time.time()
                                        ep_idx_out = len(records)
                                        for f in frames:
                                            ds.add_frame(f)
                                        ds.save_episode()
                                        enc_s = round(time.time() - t_enc, 1)
                                        rec = dict(
                                            ep=ep_idx_out,
                                            quota_index=q_idx,
                                            worker=w_id,
                                            counts=counts,
                                            columns=cur_columns,
                                            seed=seed,
                                            attempt=attempt,
                                            approach_quality=quality,
                                            elapsed_s=round(dt_sim_mask, 1),
                                            encode_s=enc_s,
                                            **stats,
                                        )
                                        records.append(rec)
                                        tmp_prog = progress_path.with_suffix(".json.tmp")
                                        tmp_prog.write_text(json.dumps(records, indent=2) + "\n")
                                        os.replace(tmp_prog, progress_path)
                                        done_n = len(records)
                                    del frames
                                    # Release the verified capture only after the episode and QA record are saved.
                                    if not args.keep_temp and tmp_dir.exists():
                                        shutil.rmtree(tmp_dir)
                                _log(
                                    f"[W{w_id} {done_n}/{len(selected)}] q{q_idx:04d} counts={counts} stacks={len(cur_columns)} "
                                    f"s={seed} -> {rec['steps']}f (sim+mask={rec['elapsed_s']}s, enc={rec['encode_s']}s)"
                                )
                                break
                            else:
                                error = RuntimeError(f"Episode q{q_idx:04d} failed all {len(attempts)} attempts; last={last_err}")
                                if not args.screen_transfers:
                                    raise error
                                # Exhaustion is local to this quota. Let other workers finish,
                                # then report failure after finalizing their accepted episodes.
                                with ds_lock:
                                    errors.append(error)
                                _log(str(error))
                        finally:
                            task_q.task_done()
                except Exception as exc:
                    stop_event.set()
                    if w_log.exists():
                        try:
                            tail_txt = w_log.read_text(errors="ignore").splitlines()[-100:]
                            (qa_dir / f"sim_worker_{w_id}_err.log").write_text("\n".join(tail_txt) + "\n")
                        except Exception:
                            pass
                    with ds_lock:
                        errors.append(exc)
                finally:
                    if worker is not None:
                        worker.close()

            threads = [
                threading.Thread(target=_worker_loop, args=(w_id,), name=f"color16-w{w_id}")
                for w_id in range(args.num_workers)
            ]
            try:
                for th in threads:
                    th.start()
                while any(th.is_alive() for th in threads):
                    for th in threads:
                        th.join(timeout=0.5)
            except KeyboardInterrupt:
                stop_event.set()
                for th in threads:
                    th.join(timeout=15.0)
                raise
            finally:
                stop_event.set()
                with ds_lock:
                    if records:
                        ds.finalize()
                if not args.keep_temp and args.staging_dir.exists():
                    shutil.rmtree(args.staging_dir, ignore_errors=True)
            if errors:
                raise RuntimeError(f"Parallel collection failed ({len(errors)} worker errors): {errors[0]}") from errors[0]
            total_s = time.time() - t_all
            total_frames = sum(r["steps"] for r in records)
            print(f"FINALIZED {args.repo_id}: {len(records)} episodes, {total_frames} frames in {total_s:.1f}s -> {args.dataset_root}", flush=True)
            return

        worker = PersistentSimWorker(qa_dir / "sim_worker.log", screen_transfers=args.screen_transfers)
        encoder_pool = ThreadPoolExecutor(max_workers=1)
        pending_encode = None

        def _flush_encode():
            nonlocal pending_encode
            if pending_encode is not None:
                pending_encode.result()
                pending_encode = None

        def _encode_and_cleanup(frames_buf, tmp_path, rec_meta, seq_label):
            t_enc = time.time()
            for f in frames_buf:
                ds.add_frame(f)
            ds.save_episode()
            rec_meta["encode_s"] = round(time.time() - t_enc, 1)
            records.append(rec_meta)
            progress_path.write_text(json.dumps(records, indent=2) + "\n")
            print(
                f"{seq_label} -> {rec_meta['steps']} frames (sim+mask={rec_meta['elapsed_s']}s, enc={rec_meta['encode_s']}s) | {rec_meta['status_counts']}",
                flush=True,
            )
            if not args.keep_temp and tmp_path.exists():
                shutil.rmtree(tmp_path)

        try:
            from color16.layout import column_options
            for seq_i, ep_spec in enumerate(selected):
                if args.audit_first_32 and seq_i == 32:
                    _flush_encode()
                    subprocess.run([sys.executable, "-B", str(COLLECT_DIR / "audit_first32.py"),
                                    str(args.dataset_root), str(qa_dir)], check=True)
                q_idx = ep_spec["index"]
                counts = ep_spec["counts"]
                columns = ep_spec["columns"]
                base_seed = ep_spec["seed"]
                t0 = time.time()
                last_err = None
                alt_cols = [list(map(list, opt)) for opt in column_options(*counts) if len(opt) <= 4]
                golden = ep_spec.get("golden_candidates") or []
                golden_seeds = {int(g["seed"]) for g in golden}
                plan_tries: list[tuple[int, list]] = [
                    (int(g["seed"]), g["columns"]) for g in golden
                ]
                for k_fb in range(args.max_retries):
                    fb_seed = base_seed + k_fb * 13
                    if fb_seed in golden_seeds:
                        continue
                    fb_cols = columns if k_fb < 5 or not alt_cols else alt_cols[(q_idx + k_fb) % len(alt_cols)]
                    plan_tries.append((fb_seed, fb_cols))
                attempts = plan_tries[: max(args.max_retries, len(golden) + 6)]
                for attempt, (seed, cur_columns) in enumerate(attempts):
                    # Fast-fail step=0 pure-RGB precheck (~0.15s) before running full simulation!
                    pre_dir = args.staging_dir / f"pre_q{q_idx:04d}_s{seed}"
                    if pre_dir.exists():
                        shutil.rmtree(pre_dir)
                    pre_res = worker.precheck_episode(counts, seed, cur_columns, args.travel_weight, pre_dir)
                    if pre_res.get("ok"):
                        pre_bgr = cv2.imread(pre_res["precheck_png"])
                        pre_rgb = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2RGB)
                        target0 = pre_res["target"]
                        color0 = target0.split("_")[0]
                        visible = any(o.color == color0 for o in base_detector.candidates(pre_rgb))
                        shutil.rmtree(pre_dir, ignore_errors=True)
                        if not visible:
                            last_err = f"fast-fail step=0 RGB miss color={color0}"
                            print(f"  [fast-fail {attempt+1}/{len(attempts)}] q{q_idx:04d} seed={seed}: {last_err}", flush=True)
                            continue
                    else:
                        shutil.rmtree(pre_dir, ignore_errors=True)

                    tmp_dir = args.staging_dir / f"q{q_idx:04d}_s{seed}_try{attempt}"
                    if tmp_dir.exists():
                        shutil.rmtree(tmp_dir)
                    sim_res = worker.run_episode(counts, seed, cur_columns, tmp_dir, travel_weight=args.travel_weight)
                    if not sim_res.get("ok"):
                        diag_info = ""
                        diag_p = tmp_dir / "diagnostic.json"
                        if diag_p.exists():
                            try:
                                dj = json.loads(diag_p.read_text())
                                tr_lines = (tmp_dir / "transitions.jsonl").read_text().strip().splitlines()
                                last_tr = json.loads(tr_lines[-1]) if tr_lines else {}
                                diag_info = (
                                    f" | step={dj.get('steps')} fail_ph={dj.get('failure_phase')} "
                                    f"err={dj.get('failure_error')} last={last_tr.get('uid')}->{last_tr.get('target')}(ph{last_tr.get('phase')}) "
                                    f"retries={len(dj.get('retry_events') or [])}"
                                )
                            except Exception:
                                pass
                        last_err = f"sim: {sim_res.get('error')}{diag_info}"
                        if not args.keep_temp and tmp_dir.exists():
                            shutil.rmtree(tmp_dir)
                        print(f"  [retry {attempt+1}/{len(attempts)}] q{q_idx:04d} seed={seed} failed: {last_err}", flush=True)
                        continue
                    _flush_encode()
                    try:
                        # Reject an entire take before any of its frames reach LeRobot.
                        quality = assess_approach(tmp_dir)
                        if quality["flags"]:
                            raise ValueError(f"approach quality: {quality['flags']}")
                        ep_idx_out = len(records)
                        qa_jpg = qa_dir / f"ep_{ep_idx_out:04d}_q{q_idx:04d}_s{seed}.jpg"
                        frames, stats = verify_and_mask_episode(tmp_dir, base_detector, qa_jpg_path=qa_jpg)
                        dt = time.time() - t0
                        rec = dict(
                            ep=ep_idx_out,
                            quota_index=q_idx,
                            counts=counts,
                            columns=cur_columns,
                            seed=seed,
                            attempt=attempt,
                            approach_quality=quality,
                            elapsed_s=round(dt, 1),
                            **stats,
                        )
                        seq_label = f"[{seq_i+1}/{len(selected)}] q{q_idx:04d} counts={counts} stacks={len(cur_columns)} seed={seed}"
                        pending_encode = encoder_pool.submit(_encode_and_cleanup, frames, tmp_dir, rec, seq_label)
                        break
                    except Exception as exc:
                        last_err = f"verify/mask: {exc}"
                        print(f"  [retry {attempt+1}/{len(attempts)}] q{q_idx:04d} seed={seed} rejected: {last_err}", flush=True)
                        if not args.keep_temp and tmp_dir.exists():
                            shutil.rmtree(tmp_dir)
                else:
                    raise RuntimeError(f"Episode q{q_idx:04d} failed all {len(attempts)} attempts; last={last_err}")
            _flush_encode()
        finally:
            try:
                _flush_encode()
            finally:
                encoder_pool.shutdown(wait=True)
                worker.close()
                if records:
                    ds.finalize()
        total_s = time.time() - t_all
        total_frames = sum(r["steps"] for r in records)
        print(f"FINALIZED {args.repo_id}: {len(records)} episodes, {total_frames} frames in {total_s:.1f}s -> {args.dataset_root}", flush=True)
        return

    ds.finalize()
    total_s = time.time() - t_all
    total_frames = sum(r["steps"] for r in records)
    print(f"FINALIZED {args.repo_id}: {len(records)} episodes, {total_frames} frames in {total_s:.1f}s -> {args.dataset_root}", flush=True)


if __name__ == "__main__":
    main()
