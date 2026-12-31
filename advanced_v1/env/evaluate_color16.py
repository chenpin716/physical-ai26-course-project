"""Closed-loop Pi0.5 policy evaluation for Color16 V1 (`Diagnostic-Color16-Scene-v0`).

STRICT SEPARATION:
- Policy observations during rollout use ONLY:
    1) `front` RGB (480x640x3 uint8) masked by pure-RGB `OnlineRGBController`
       (`LightingRims` + `PickVisibility` + `BitmaskDPPlanner` + `destination_mask` + `overlay`)
    2) `wrist` RGB (480x640x3 uint8, untouched)
    3) `joint_pos` (9-dim Franka proprioception, plus exact FK `panda_hand` XYZ & finger opening)
    4) Fixed 5-command SADP text (`Pick/Place/Stack the bowl.`, `Pick/Place the cup.`)
- Zero simulator ground-truth object poses are read during the rollout loop.
- On every `switched=True`, `policy.reset()` immediately flushes stale action chunks.
- Independent physical scoring reads object poses ONLY AFTER the episode terminates.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(os.environ.get("PHYSICALAI_REPO_ROOT", str(Path(__file__).resolve().parents[2])))
COLLECT_DIR = Path(os.environ.get("COLOR16_COLLECT_DIR", str(Path(__file__).resolve().parents[1] / "lib")))
VISION_DIR = COLLECT_DIR / "vision"
for _p in (str(Path.home() / "tf_fork"), str(Path(__file__).resolve().parent), str(REPO_ROOT), str(COLLECT_DIR), str(VISION_DIR)):
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)

os.environ.setdefault("COLOR16_BASKETS", "farther")

import cv2
import numpy as np

from color16.eval_report import classify_object_failure, write_summary_and_report
from color16.layout import BASKET_PROFILE, BINS, L, column_options
from color16.time_budget import FPS, episode_seconds


@dataclass(frozen=True)
class EvalCase:
    name: str
    counts: tuple[int, int, int, int]  # (black, gray, orange, white)
    seed: int
    columns: int


SUITES: dict[str, list[EvalCase]] = {
    "smoke": [
        EvalCase("s01_single_bowl", (1, 0, 0, 0), 50001, 1),
        EvalCase("s02_single_cup", (0, 0, 1, 0), 50002, 1),
        EvalCase("s03_4obj_mixed", (1, 1, 1, 1), 50003, 1),
        EvalCase("s04_8obj_mixed", (2, 2, 2, 2), 50004, 2),
    ],
    "standard": [
        # 4 small (1-4 objects)
        EvalCase("e01_1bowl", (1, 0, 0, 0), 50100, 1),
        EvalCase("e02_1cup", (0, 0, 0, 1), 50101, 1),
        EvalCase("e03_2stack_mixed", (1, 1, 0, 0), 50102, 1),
        EvalCase("e04_4obj_allcolors", (1, 1, 1, 1), 50103, 1),
        # 4 medium (6-8 objects)
        EvalCase("e05_6obj_stack2", (2, 1, 2, 1), 50104, 1),
        EvalCase("e06_8obj_2stacks", (2, 2, 2, 2), 50105, 2),
        EvalCase("e07_8obj_3stacks", (2, 2, 2, 2), 50106, 3),
        EvalCase("e08_8obj_4stacks", (2, 2, 2, 2), 50107, 4),
        # 4 large (10-12 objects)
        EvalCase("e09_10obj_2stacks", (3, 2, 3, 2), 50108, 2),
        EvalCase("e10_12obj_2stacks", (3, 3, 3, 3), 50109, 2),
        EvalCase("e11_12obj_3stacks", (3, 3, 3, 3), 50110, 3),
        EvalCase("e12_12obj_4stacks", (3, 3, 3, 3), 50111, 4),
        # 4 full (16 objects, 1-4 mixed bowl stacks)
        EvalCase("e13_16obj_2stacks", (4, 4, 4, 4), 50112, 2),
        EvalCase("e14_16obj_3stacks", (4, 4, 4, 4), 50113, 3),
        EvalCase("e15_16obj_4stacks", (4, 4, 4, 4), 50114, 4),
        EvalCase("e16_16obj_3stacks_b", (4, 4, 4, 4), 50115, 3),
    ],
    "full16": [
        EvalCase(f"f{i + 1:02d}_16obj_c{(i % 3) + 2}", (4, 4, 4, 4), 50200 + i, (i % 3) + 2)
        for i in range(10)
    ],
    "per_object_1to4": [
        # Black bowls 1..4 (tests single, 2-stack, 2+1 stacks, 2+2/3+1 stacks)
        EvalCase("p01_black_1", (1, 0, 0, 0), 50300, 1),
        EvalCase("p02_black_2", (2, 0, 0, 0), 50301, 1),
        EvalCase("p03_black_3", (3, 0, 0, 0), 50302, 2),
        EvalCase("p04_black_4", (4, 0, 0, 0), 50303, 2),
        # Gray bowls 1..4 (tests single, two singles, 3-stack, 4-stack)
        EvalCase("p05_gray_1", (0, 1, 0, 0), 50304, 1),
        EvalCase("p06_gray_2", (0, 2, 0, 0), 50305, 2),
        EvalCase("p07_gray_3", (0, 3, 0, 0), 50306, 1),
        EvalCase("p08_gray_4", (0, 4, 0, 0), 50307, 1),
        # Orange cups 1..4
        EvalCase("p09_orange_1", (0, 0, 1, 0), 50308, 1),
        EvalCase("p10_orange_2", (0, 0, 2, 0), 50309, 1),
        EvalCase("p11_orange_3", (0, 0, 3, 0), 50310, 1),
        EvalCase("p12_orange_4", (0, 0, 4, 0), 50311, 1),
        # White cups 1..4
        EvalCase("p13_white_1", (0, 0, 0, 1), 50312, 1),
        EvalCase("p14_white_2", (0, 0, 0, 2), 50313, 1),
        EvalCase("p15_white_3", (0, 0, 0, 3), 50314, 1),
        EvalCase("p16_white_4", (0, 0, 0, 4), 50315, 1),
        # Mixed all 4 colors: 1..4 each (4, 8, 12, 16 objects)
        EvalCase("p17_mixed_1each_4obj", (1, 1, 1, 1), 50316, 1),
        EvalCase("p18_mixed_2each_8obj", (2, 2, 2, 2), 50317, 2),
        EvalCase("p19_mixed_3each_12obj", (3, 3, 3, 3), 50318, 2),
        EvalCase("p20_mixed_4each_16obj", (4, 4, 4, 4), 50319, 2),
    ],
}


def _in_basket(x: float, y: float, basket_name: str, margin: float = 0.01) -> bool:
    bx, by, bw, bd = BINS[basket_name]
    return abs(x - bx) <= (bw / 2.0 + margin) and abs(y - by) <= (bd / 2.0 + margin)


def score_final_state(
    active_uids: list[str],
    positions: dict[str, tuple[float, float, float]],
    upright: dict[str, float],
    speeds: dict[str, float],
) -> dict:
    """Independent post-episode physical evaluation of Color16 sorting quality.

    This function is ONLY called after rollout terminates.
    """
    per_obj: dict[str, dict] = {}
    bowls_ok = 0
    bowls_total = 0
    cups_ok = 0
    cups_total = 0
    wrong_basket = 0
    cup_xy_in_red: list[tuple[float, float]] = []
    green_bowls: dict[str, list[tuple[str, float, float, float]]] = {"black": [], "gray": []}

    for uid in active_uids:
        color = uid.split("_")[0]
        is_bowl = color in ("black", "gray")
        x, y, z = positions[uid]
        up = float(upright[uid])
        spd = float(speeds[uid])
        in_green = _in_basket(x, y, "green")
        in_red = _in_basket(x, y, "red")

        if is_bowl:
            bowls_total += 1
            if in_red:
                wrong_basket += 1
            ok = in_green and (up > 0.90) and (spd < 0.25) and (z >= L.BASKET_FLOOR_Z - 0.025)
            if ok:
                green_bowls[color].append((uid, x, y, z))
            per_obj[uid] = dict(
                kind="bowl",
                color=color,
                in_target_basket=in_green,
                in_wrong_basket=in_red,
                upright=round(up, 4),
                speed_m_s=round(spd, 4),
                xyz=[round(x, 4), round(y, 4), round(z, 4)],
                base_ok=ok,
            )
        else:
            cups_total += 1
            if in_green:
                wrong_basket += 1
            on_floor = abs(z - L.BASKET_FLOOR_Z) <= 0.035
            ok = in_red and (up > 0.90) and (spd < 0.08) and on_floor
            if ok:
                cup_xy_in_red.append((x, y))
            per_obj[uid] = dict(
                kind="cup",
                color=color,
                in_target_basket=in_red,
                in_wrong_basket=in_green,
                upright=round(up, 4),
                speed_m_s=round(spd, 4),
                on_floor=on_floor,
                xyz=[round(x, 4), round(y, 4), round(z, 4)],
                ok=ok,
            )

    # Check cup non-overlap separation (>= 0.055 m; physical cup rim diameter is ~0.068 m so two
    # upright cups standing side-by-side on the floor sit at ~0.068 m; < 0.055 m means stacked/nested).
    cup_uids_in_red = [
        (uid, (info["xyz"][0], info["xyz"][1]))
        for uid, info in per_obj.items()
        if info["kind"] == "cup" and info["ok"]
    ]
    min_cup_gap = min((math.dist(a[1], b[1]) for a, b in combinations(cup_uids_in_red, 2)), default=None)
    overlapping_cups: set[str] = set()
    for (ua, pa), (ub, pb) in combinations(cup_uids_in_red, 2):
        if math.dist(pa, pb) < 0.055:
            overlapping_cups.add(ua)
            overlapping_cups.add(ub)
    cups_separated = len(overlapping_cups) == 0
    for uid, info in per_obj.items():
        if info["kind"] == "cup":
            if uid in overlapping_cups:
                info["ok"] = False
                info["cup_overlapped"] = True
            if info["ok"]:
                cups_ok += 1

    # Check bowl color-separated stacking inside green_basket:
    # 1) Same-color bowls form one vertical stack (xy within 0.045 m of base, z steps ~0.055 m).
    # 2) Black and gray stacks must NOT be stacked on top of each other (base xy >= 0.09 m apart).
    stack_ok_by_color: dict[str, bool] = {}
    bases_xy: dict[str, tuple[float, float]] = {}
    for color in ("black", "gray"):
        items = sorted(green_bowls[color], key=lambda t: t[3])
        if not items:
            stack_ok_by_color[color] = True
            continue
        bx, by, bz = items[0][1], items[0][2], items[0][3]
        bases_xy[color] = (bx, by)
        valid_count = 0
        for lvl, (uid, x, y, z) in enumerate(items):
            xy_err = math.hypot(x - bx, y - by)
            expected_z = L.BASKET_FLOOR_Z + lvl * L.BOWL_STACK_STEP
            z_err = abs(z - expected_z)
            lvl_ok = (xy_err <= 0.045) and (z_err <= 0.030)
            per_obj[uid]["stack_level"] = lvl
            per_obj[uid]["stack_xy_err_m"] = round(xy_err, 4)
            per_obj[uid]["stack_z_err_m"] = round(z_err, 4)
            per_obj[uid]["ok"] = bool(per_obj[uid]["base_ok"] and lvl_ok)
            if per_obj[uid]["ok"]:
                valid_count += 1
        stack_ok_by_color[color] = valid_count == len(items)

    # Ensure black and gray stacks are separated (no mixed-color stack in green_basket).
    stacks_separated = True
    if "black" in bases_xy and "gray" in bases_xy:
        stacks_separated = math.dist(bases_xy["black"], bases_xy["gray"]) >= 0.09
    if not stacks_separated:
        for uid, info in per_obj.items():
            if info["kind"] == "bowl":
                info["ok"] = False

    for uid, info in per_obj.items():
        if info["kind"] == "bowl":
            info.setdefault("ok", False)
            if info["ok"]:
                bowls_ok += 1
        info["failure_reason"] = classify_object_failure(
            info,
            bowls_separated=stacks_separated,
            cups_separated=cups_separated,
        )

    total = len(active_uids)
    completed = bowls_ok + cups_ok
    delivered = sum(1 for info in per_obj.values() if info.get("in_target_basket"))
    return dict(
        total_objects=total,
        completed_objects=completed,
        object_completion_rate=completed / total if total else 1.0,
        basket_delivered=delivered,
        basket_delivery_rate=delivered / total if total else 1.0,
        full_success=(completed == total and wrong_basket == 0),
        bowls_total=bowls_total,
        bowls_ok=bowls_ok,
        bowl_completion_rate=(bowls_ok / bowls_total) if bowls_total else None,
        bowl_stack_separated=stacks_separated,
        cups_total=cups_total,
        cups_ok=cups_ok,
        cup_completion_rate=(cups_ok / cups_total) if cups_total else None,
        min_cup_gap_m=round(min_cup_gap, 4) if min_cup_gap is not None else None,
        wrong_basket=wrong_basket,
        per_object=per_obj,
    )


def _read_post_episode_gt(env, active_uids: list[str]):
    """Read ground-truth local centres, bottoms, uprightness, speeds AFTER rollout ends."""
    from simulator.tasks.tableware_sorting_multi import tableware_sorting_multi_env_cfg as base
    from color16.scene import template

    origin = env.scene.env_origins[0].cpu().numpy()
    positions: dict[str, tuple[float, float, float]] = {}
    upright: dict[str, float] = {}
    speeds: dict[str, float] = {}

    for uid in active_uids:
        obj = env.scene[uid]
        p = obj.data.root_pos_w[0].cpu().numpy() - origin
        q = obj.data.root_quat_w[0].cpu().numpy()  # (w, x, y, z)
        v = obj.data.root_lin_vel_w[0].cpu().numpy()
        _, offset, bottom = base._bounds(template(uid))
        # Rotate local XY center offset by object yaw/quaternion
        w, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        ox, oy = float(offset[0]), float(offset[1])
        rx = (1.0 - 2.0 * (qy * qy + qz * qz)) * ox + 2.0 * (qx * qy - w * qz) * oy
        ry = 2.0 * (qx * qy + w * qz) * ox + (1.0 - 2.0 * (qx * qx + qz * qz)) * oy
        positions[uid] = (float(p[0] + rx), float(p[1] + ry), float(p[2] + bottom))
        upright[uid] = float(1.0 - 2.0 * (qx * qx + qy * qy))
        speeds[uid] = float(np.linalg.norm(v))
    return positions, upright, speeds


def _reset_round_counter(env) -> None:
    em = getattr(env, "event_manager", None)
    if em is None:
        return
    for terms in getattr(em, "_mode_term_cfgs", {}).values():
        for cfg in terms:
            fn = getattr(cfg, "func", None)
            if hasattr(fn, "rounds"):
                fn.rounds = [0] * env.num_envs


class _Mp4Recorder:
    def __init__(self, path: Path, fps: int = 30) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            [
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
                "1280x520",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(
        self,
        front_masked: np.ndarray,
        wrist_raw: np.ndarray,
        *,
        step: int,
        limit: int,
        task_text: str,
        mode: str,
        mask_enabled: bool,
        switches: int,
        recoveries: int,
    ) -> None:
        bar = np.full((40, 1280, 3), 24, dtype=np.uint8)
        hud_l = f"CMD: {task_text}  |  MODE: {mode.upper()}  |  MASK: {'ON' if mask_enabled else 'OFF'}"
        hud_r = f"STEP {step}/{limit}  SW:{switches}  REC:{recoveries}"
        cv2.putText(bar, hud_l, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (110, 255, 220), 2, cv2.LINE_AA)
        cv2.putText(bar, hud_r, (900, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (215, 225, 255), 2, cv2.LINE_AA)
        body = np.hstack([front_masked, wrist_raw])
        frame = np.vstack([bar, body])
        assert self.proc.stdin is not None
        self.proc.stdin.write(frame.tobytes())

    def close(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        self.proc.wait()


def source_stacks_for_case(case: EvalCase):
    """Build valid `color16.layout.sample(..., stacks=...)` spec for any EvalCase."""
    if case.counts[0] + case.counts[1] == 0:
        return None
    opts = column_options(*case.counts)
    matching = [cols for cols in opts if len(cols) == case.columns]
    # Prefer mixed-color columns when available to stress-test mixed stacks!
    mixed = [cols for cols in matching if any(len(set(col)) > 1 for col in cols)]
    pool = mixed or matching or opts
    chosen = pool[case.seed % len(pool)]
    return {"columns": [list(col) for col in chosen]}


def build_cases(args) -> list[EvalCase]:
    if args.counts is not None:
        counts = tuple(int(x) for x in args.counts)
        if len(counts) != 4 or sum(counts) <= 0:
            raise ValueError("--counts must be 4 integers (black gray orange white) with sum > 0")
        return [EvalCase(f"custom_s{args.seed}", counts, int(args.seed), int(args.columns))]
    cases = list(SUITES[args.suite])
    if args.max_episodes is not None:
        cases = cases[: args.max_episodes]
    return cases


def main() -> None:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Closed-loop Pi0.5 evaluation for Color16 V1")
    parser.add_argument("--checkpoint", required=True, help="Path to LeRobot Pi0.5 pretrained_model dir")
    parser.add_argument("--output-dir", required=True, help="Directory for summary.json and optional videos")
    parser.add_argument("--suite", choices=sorted(SUITES.keys()), default="standard")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--counts", nargs=4, type=int, default=None, help="Custom counts: B G O W")
    parser.add_argument("--seed", type=int, default=50001)
    parser.add_argument("--columns", type=int, default=2)
    parser.add_argument("--mode", choices=("dp", "fixed"), default="dp")
    parser.add_argument("--no-mask", action="store_true", help="Ablation: disable front RGB target mask")
    parser.add_argument("--tracker", choices=("training", "continuous"), default="training", help="Pick mask visibility tracker")
    parser.add_argument("--n-action-steps", type=int, default=50, help="Override Pi0.5 n_action_steps")
    parser.add_argument("--pick-horizon", type=int, default=None, help="Optional n_action_steps override for Pick stages")
    parser.add_argument("--place-horizon", type=int, default=None, help="Optional n_action_steps override for Place/Stack stages")
    parser.add_argument("--ensemble-stride", type=int, default=0, help="If >0, enable receding-horizon temporal ensembling querying every K steps")
    parser.add_argument("--ensemble-decay", type=float, default=0.03, help="Temporal ensembling exponential decay weight per step age")
    parser.add_argument("--verify-grip", action="store_true", help="Cross-check cup and bowl lifts using wrist RGB, front RGB and grip width")
    parser.add_argument("--tilted-rim", action="store_true", help="Check previously selected gray stacks for tilted rims")
    parser.add_argument("--lift-check", action="store_true", help="Use two-view tilted bowl evidence with --verify-grip")
    parser.add_argument("--risk-dp", action="store_true", help="Calibrate DP cup geometry and favor clear retries around failed stacks")
    parser.add_argument("--stack-clearance", action="store_true", help="Defer cups adjacent to visible tall bowl stacks")
    parser.add_argument("--first-pass", action="store_true", help="Bound local retries, refresh final approach, verify cup settling")
    parser.add_argument("--release-damping", action="store_true", help="Damp final approach with --rim-servo")
    parser.add_argument("--rim-guard", action="store_true", help="Replan sustained sideways misses over tall bowls")
    parser.add_argument("--rim-recovery", action="store_true", help="Replan a diverging open approach above a tall bowl stack")
    parser.add_argument("--rim-step", action="store_true", help="Bound net XY step near wrist-verified bowl rims")
    parser.add_argument("--wrist-rim", action="store_true", help="Check tall bowl depth from wrist RGB during Pick")
    parser.add_argument("--rim-servo", action="store_true", help="Bounded RGB pick alignment with --safety-filter")
    parser.add_argument("--safety-filter", action="store_true", help="Enable pure-RGB 3D kinematic CBF safety filter during transit")
    parser.add_argument("--policy-device", default="cuda")
    parser.add_argument("--max-steps-scale", type=float, default=1.35, help="Step budget multiplier vs expert limit")
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-every", type=int, default=1, help="Record every Nth episode when --record-video")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    if not args.enable_cameras:
        parser.error("must pass --enable_cameras")
    if BASKET_PROFILE != "farther":
        raise RuntimeError(f"Expected COLOR16_BASKETS=farther, got {BASKET_PROFILE!r}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = build_cases(args)

    launcher = AppLauncher(args)
    try:
        import gymnasium as gym
        import torch

        from color16.closed_loop import OnlinePickTracker, OnlineRGBController, make_robust_detector
        from color16.wrist_rim import RimGuard, RimRecovery, WristRimDepth
        from color16.safety_control import KinematicSafetyFilter, ReleaseDamper, RimServo, TemporalEnsembleBuffer, build_pure_rgb_obstacles
        from color16.scene import TASK_ID, ColorCfg
        from pick_visibility import PickVisibility
        from scripts.rollout_policy import LeRobotSyncPolicy, get_camera_infos

        cfg = ColorCfg()
        cfg.scene.num_envs = 1
        cfg.seed = cases[0].seed
        cfg.recorders = None
        cfg.use_joint_position_actions()
        cfg.num_rerenders_on_reset = 2
        cfg.outer_white_first = True
        cfg.space_white_pair = False
        cfg.white_rightward = True
        cfg.full_row_outward = False
        cfg.orange_row_outward = True
        cfg.travel_weight = 0.22
        cfg.color_counts = (4, 4, 4, 4)
        cfg.episode_length_s = 300.0

        env = gym.make(TASK_ID, cfg=cfg).unwrapped
        try:
            obs, _ = env.reset()
            camera_infos = get_camera_infos(env, obs["policy"])
            policy = LeRobotSyncPolicy(
                policy_type="pi05",
                pretrained_name_or_path=str(Path(args.checkpoint).resolve()),
                camera_infos=camera_infos,
                actions_per_chunk=args.n_action_steps,
                device=args.policy_device,
            )
            pick_horizon = int(args.pick_horizon) if args.pick_horizon is not None else int(args.n_action_steps)
            place_horizon = int(args.place_horizon) if args.place_horizon is not None else int(args.n_action_steps)

            def _sync_policy_horizon(cmd_text: str) -> None:
                target_h = pick_horizon if cmd_text.startswith("Pick") else place_horizon
                if getattr(policy.policy.config, "n_action_steps", None) != target_h:
                    policy.policy.config.n_action_steps = target_h
                policy.reset()

            detector = make_robust_detector()
            robot = env.scene["robot"]
            hand_id = robot.find_bodies("panda_hand")[0][0]
            jac_index = hand_id - 1 if robot.is_fixed_base else hand_id
            finger_ids = robot.find_joints(["panda_finger_joint1", "panda_finger_joint2"], preserve_order=True)[0]
            ensemble = (
                TemporalEnsembleBuffer(query_stride=int(args.ensemble_stride), decay=float(args.ensemble_decay))
                if int(args.ensemble_stride) > 0
                else None
            )
            if args.rim_guard and not args.rim_step:
                raise ValueError("--rim-guard requires --rim-step")
            if args.rim_recovery and not args.rim_step:
                raise ValueError("--rim-recovery requires --rim-step")
            if args.rim_step and not args.wrist_rim:
                raise ValueError("--rim-step requires --wrist-rim")
            if args.wrist_rim and not args.rim_servo:
                raise ValueError("--wrist-rim requires --rim-servo")
            if args.release_damping and not args.rim_servo:
                raise ValueError("--release-damping requires --rim-servo")
            if args.rim_servo and (not args.safety_filter or args.no_mask):
                raise ValueError("--rim-servo requires --safety-filter and target masks")
            limits = robot.data.soft_joint_pos_limits[0, :7].cpu().numpy() if args.rim_servo else None
            safety_filter = KinematicSafetyFilter() if args.safety_filter else None

            def _predict_unnormalized_chunk(p_obs: dict) -> np.ndarray:
                obs_prepared = policy._prepare_batch(p_obs, [0])
                with torch.inference_mode():
                    raw_chunk = policy.policy.predict_action_chunk(obs_prepared)
                    t_len = int(raw_chunk.shape[1])
                    unnorm = torch.cat([policy.postprocessor(raw_chunk[:, k]) for k in range(t_len)], dim=0)
                return unnorm.detach().cpu().numpy()

            results = []
            t_all = time.monotonic()

            for idx, case in enumerate(cases):
                t0 = time.monotonic()
                env.cfg.seed = case.seed
                env.cfg.source_stacks = source_stacks_for_case(case)
                env.cfg.color_counts = tuple(case.counts)
                _reset_round_counter(env)
                obs, _ = env.reset()
                # Capture robot's default high-view open-gripper joint pose (pure proprioception, zero object GT).
                q_home = robot.data.default_joint_pos[:, :7].clone()
                # Flush 6 no-op render frames so IsaacSim RTX TAA/exposure clears previous-episode ghosting!
                q_hold = robot.data.joint_pos[:, :7].clone()
                noop_act = torch.cat([q_hold, torch.ones((1, 1), device=q_hold.device)], dim=-1)
                with torch.inference_mode():
                    for warm in range(6):
                        obs, _, _, _, _ = env.step(noop_act)
                        if warm == 4:
                            prior_front = obs["policy"]["front"][0].cpu().numpy().astype(np.uint8)

                # Compute generous policy step limit (expert budget * scale, >= 900 steps).
                base_limit = FPS * episode_seconds(case.counts)
                max_steps = max(900, int(round(base_limit * args.max_steps_scale)))

                damper = ReleaseDamper() if args.release_damping else None
                guard = RimGuard() if args.rim_guard else None
                recovery = RimRecovery() if args.rim_recovery else None
                wrist_rim = WristRimDepth() if args.wrist_rim else None
                servo = RimServo() if args.rim_servo else None
                ctrl = OnlineRGBController(
                    detector,
                    mode=args.mode,
                    mask_enabled=not args.no_mask,
                    verify_grip=args.verify_grip,
                    stack_clearance=args.stack_clearance,
                    risk_dp=args.risk_dp,
                    lift_check=args.lift_check,
                    tilted_rim=args.tilted_rim,
                    first_pass=args.first_pass,
                    visibility_cls=PickVisibility if args.tracker == "training" else OnlinePickTracker,
                )
                policy.reset()
                if ensemble is not None:
                    ensemble.reset()
                if safety_filter is not None:
                    safety_filter.reset()

                recorder = None
                video_path = None
                if args.record_video and (idx % max(1, args.video_every) == 0):
                    video_path = out_dir / "videos" / f"{case.name}.mp4"
                    recorder = _Mp4Recorder(video_path, fps=FPS)

                ctrl.prime_inventory(prior_front, obs["policy"]["front"][0].cpu().numpy().astype(np.uint8))
                steps_run = 0
                step = 0
                try:
                    while step < max_steps:
                        front_rgb = obs["policy"]["front"][0].cpu().numpy().astype(np.uint8)
                        wrist_rgb = obs["policy"]["wrist"][0].cpu().numpy().astype(np.uint8)

                        # Pure proprioception (exact FK of joint_pos, zero object GT!)
                        origin = env.scene.env_origins[0]
                        hand_pose = robot.data.body_link_pose_w[0, hand_id, :7].clone()
                        hand_pose[:3] -= origin
                        pose = hand_pose.cpu().tolist()
                        ee_xyz = tuple(pose[:3])
                        finger_open = float(robot.data.joint_pos[0, finger_ids].sum().item())

                        sideways = guard is not None and guard.lost(ctrl.active, step)
                        lost = sideways or (recovery is not None and recovery.lost(ctrl.active, step))
                        masked_front, task_text, switched = ctrl.step(
                            step, front_rgb, ee_xyz, finger_open, wrist_rgb=wrist_rgb, lost_alignment=lost)
                        if (sideways and ctrl.action_mode == "recover_empty"
                                and ctrl.last_event.get("recovery_reason") == "pick_alignment_lost"):
                            ctrl.last_event.update(cross_mm=round(guard.cross_mm, 2), cross_frames=guard.strikes)
                        if switched:
                            if task_text:
                                _sync_policy_horizon(task_text)
                            else:
                                policy.reset()
                            if ensemble is not None:
                                ensemble.reset()
                        if ctrl.done or ctrl.stop_reason:
                            steps_run = step
                            break

                        # P0-A / P1-1 explicit action modes:
                        # 1) recover_empty: open gripper and smoothly return to high home view BEFORE next DP selection.
                        if ctrl.action_mode == "recover_empty":
                            q_start = robot.data.joint_pos[:, :7].clone()
                            # Alternating 2D (base yaw + shoulder/elbow reach) breaks both X and Y fixed-point Pick misses.
                            dj1, dj2, dj4 = (
                                (0.0, 0.0, 0.0),
                                (0.03, 0.0, 0.0),
                                (-0.03, 0.0, 0.0),
                                (0.0, 0.03, -0.04),
                                (0.0, -0.03, 0.04),
                                (0.04, 0.02, -0.03),
                                (-0.04, -0.02, 0.03),
                            )[ctrl.recoveries % 7]
                            q_target = q_home.clone()
                            q_target[0, 0] += dj1
                            q_target[0, 1] += dj2
                            q_target[0, 3] += dj4
                            n_rec_ticks = 20
                            for k_rec in range(1, n_rec_ticks + 1):
                                if step >= max_steps:
                                    break
                                alpha = k_rec / float(n_rec_ticks)
                                q_cmd = (1.0 - alpha) * q_start + alpha * q_target
                                rec_act = torch.cat([q_cmd, torch.ones((1, 1), device=q_cmd.device)], dim=-1)
                                obs, _, terminated, truncated, _ = env.step(rec_act)
                                step += 1
                                steps_run = step
                                if bool(terminated[0]) or bool(truncated[0]):
                                    break
                            ctrl.notify_recovery_complete()
                            policy.reset()
                            if ensemble is not None:
                                ensemble.reset()
                            continue

                        # 2) recover_holding: NEVER open gripper! Hold current pose briefly, clear chunk cache, re-observe.
                        if ctrl.action_mode == "recover_holding":
                            q_hold_cur = robot.data.joint_pos[:, :7].clone()
                            hold_closed = torch.cat([q_hold_cur, -torch.ones((1, 1), device=q_hold_cur.device)], dim=-1)
                            for _ in range(4):
                                if step >= max_steps:
                                    break
                                obs, _, terminated, truncated, _ = env.step(hold_closed)
                                step += 1
                                steps_run = step
                                if bool(terminated[0]) or bool(truncated[0]):
                                    break
                            ctrl.notify_recovery_complete()
                            policy.reset()
                            if ensemble is not None:
                                ensemble.reset()
                            continue

                        # 3) noop: no active target (occluded / pending verify / empty scan) -> NEVER feed fake command to Pi0.5!
                        if ctrl.action_mode == "noop" or not task_text:
                            q_hold_cur = robot.data.joint_pos[:, :7].clone()
                            grip_sign = 1.0 if finger_open >= ctrl.cfg.grip_open_min_m * 0.5 else -1.0
                            noop_step_act = torch.cat(
                                [q_hold_cur, torch.full((1, 1), grip_sign, device=q_hold_cur.device)], dim=-1
                            )
                            obs, _, terminated, truncated, _ = env.step(noop_step_act)
                            step += 1
                            steps_run = step
                            if bool(terminated[0]) or bool(truncated[0]):
                                break
                            continue

                        if recorder is not None:
                            recorder.write(
                                masked_front,
                                wrist_rgb,
                                step=step,
                                limit=max_steps,
                                task_text=task_text,
                                mode=args.mode,
                                mask_enabled=not args.no_mask,
                                switches=len(ctrl.switches),
                                recoveries=ctrl.recoveries,
                            )

                        # Build policy observation dict (only masked front + raw wrist + joint_pos + task_text).
                        policy_obs = {
                            "front": torch.from_numpy(masked_front).unsqueeze(0),
                            "wrist": obs["policy"]["wrist"],
                            "joint_pos": obs["policy"]["joint_pos"],
                            "task_description": task_text,
                        }
                        if ensemble is not None:
                            act_np = ensemble.step(lambda: _predict_unnormalized_chunk(policy_obs))
                            action = torch.from_numpy(act_np).unsqueeze(0).to(env.device)
                        else:
                            action = policy.get_action(policy_obs).to(env.device)

                        if safety_filter is not None and ctrl.active is not None:
                            obs_list = build_pure_rgb_obstacles(
                                ctrl.last_targets,
                                active_uid=ctrl.active.uid,
                                placed=ctrl.placed,
                                active_slot=ctrl.active_cue.slot if (ctrl.held and ctrl.active_cue is not None) else None,
                            )
                            jac = robot.root_physx_view.get_jacobians()[0, jac_index, :, :7].detach().cpu().numpy()
                            jac_pos = jac[:3]
                            q_curr_7 = robot.data.joint_pos[0, :7].detach().cpu().numpy()
                            proposed = action[0].detach().cpu().numpy()
                            safe_np, intervened, violation = safety_filter.filter_action(
                                ee_xyz,
                                jac_pos,
                                q_curr_7,
                                proposed,
                                obs_list,
                                ctrl.active_goal_xy(),
                                is_holding=ctrl.held,
                            )
                            if servo is not None and not ctrl.held and not intervened and finger_open >= .045:
                                quat = pose[3:]
                                offset = None
                                if wrist_rim is not None:
                                    fit = wrist_rim.observe(ctrl.active, ctrl._stage_steps - 1, wrist_rgb, ee_xyz, quat)
                                    offset = wrist_rim.offset
                                    if fit is not None:
                                        ctrl._emit_event(step, "wrist_rim_fit", track_id=ctrl.active.track_id,
                                                         level=ctrl.active.est_level, ee_z=ee_xyz[2])
                                        ctrl.last_event.update(fit)
                                if guard is not None:
                                    guard.observe(ctrl.active, step, ctrl._stage_steps - 1, ee_xyz, quat,
                                                  finger_open, safe_np, offset)
                                safe_np, correction = servo.correct(ctrl.active, ee_xyz, quat, jac, q_curr_7,
                                                                    safe_np, finger_open, limits, rim_offset=offset,
                                                                    project_step=args.rim_step)
                                if correction is not None:
                                    ctrl._emit_event(step, "rim_alignment", track_id=ctrl.active.track_id,
                                                     ee_z=ee_xyz[2], finger_opening_m=finger_open,
                                                     mask_valid=ctrl._last_mask_valid)
                                    ctrl.last_event.update(correction)
                                    if recovery is not None and offset is not None:
                                        recovery.observe(ctrl.active, step, correction["error_mm"])
                            if damper is not None and ctrl.held and ctrl.active_cue is not None:
                                safe_np, detail = damper.update(step, ctrl.active_cue, ee_xyz, finger_open,
                                                               jac, q_curr_7, safe_np, limits, protected=intervened)
                                if detail is not None:
                                    ctrl._emit_event(step, "release_approach", track_id=ctrl.active.track_id,
                                                     slot=ctrl.active_cue.slot, level=ctrl.active_cue.level,
                                                     ee_z=ee_xyz[2], finger_opening_m=finger_open)
                                    ctrl.last_event.update(detail)
                            # Sparse, read-only approach samples aligned with offline policy diagnostics.
                            age = ctrl._stage_steps - 1
                            if (not ctrl.held and ctrl.active.kind == "bowl" and ctrl.active.est_level >= 2
                                    and age in (0, 9, 24, 49, 74, 99, 124, 149)):
                                ctrl._emit_event(step, "bowl_approach_sample", track_id=ctrl.active.track_id,
                                                 ee_z=ee_xyz[2], finger_opening_m=finger_open,
                                                 mask_valid=ctrl._last_mask_valid)
                                ctrl.last_event.update(age=int(age), ee_xyz=list(ee_xyz),
                                                       target_uv=[float(ctrl.active.u), float(ctrl.active.v)],
                                                       joint_pos=q_curr_7.tolist(), proposed=proposed.tolist(),
                                                       applied=safe_np.tolist())
                            if intervened:
                                ctrl._emit_event(step, "safety_intervention", ee_z=ee_xyz[2],
                                                 finger_opening_m=finger_open, text=task_text,
                                                 track_id=ctrl.active.track_id if ctrl.active else "")
                                ctrl.last_event.update(violation=float(violation), ee_xyz=list(ee_xyz))
                            action = torch.from_numpy(safe_np).unsqueeze(0).to(env.device)

                        obs, _, terminated, truncated, _ = env.step(action)
                        step += 1
                        steps_run = step
                        if bool(terminated[0]) or bool(truncated[0]):
                            break
                finally:
                    if recorder is not None:
                        recorder.close()

                # Write per-episode structured diagnostics (P1-4)
                events_dir = out_dir / "events"
                events_dir.mkdir(parents=True, exist_ok=True)
                events_path = events_dir / f"{case.name}.events.jsonl"
                first_dev_step = None
                with events_path.open("w") as ef:
                    for ev in ctrl.events:
                        row = dict(ev, remaining_steps=max(0, max_steps - int(ev["step"])))
                        if first_dev_step is None and ev["event"] in (
                            "pick_failed",
                            "place_dropped",
                            "place_timeout_holding",
                            "place_timeout_failed",
                            "place_unconfirmed_failed",
                        ):
                            first_dev_step = int(ev["step"])
                        ef.write(json.dumps(row) + "\n")

                # Independent POST-EPISODE GT scoring (never visible during rollout!)
                active_uids = sorted(env.color_layouts[0].poses().keys())
                positions, upright, speeds = _read_post_episode_gt(env, active_uids)
                score = score_final_state(active_uids, positions, upright, speeds)
                elapsed_s = round(time.monotonic() - t0, 1)

                ep_rec = dict(
                    name=case.name,
                    counts=list(case.counts),
                    seed=case.seed,
                    columns=case.columns,
                    steps=steps_run,
                    max_steps=max_steps,
                    controller_done=ctrl.done,
                    controller_stop_reason=ctrl.stop_reason,
                    unresolved_cup_slots=sorted(ctrl._unstable_slots | ctrl._settling.keys()),
                    switches=len(ctrl.switches),
                    recoveries=ctrl.recoveries,
                    wrong_grasp_recoveries=ctrl.wrong_grasp_recoveries,
                    safety_interventions=safety_filter.interventions if safety_filter is not None else 0,
                    unconfirmed_commits=ctrl.unconfirmed_commits,
                    place_outcomes=dict(ctrl.place_outcomes),
                    first_deviation_step=first_dev_step,
                    events_path=str(events_path),
                    elapsed_s=elapsed_s,
                    video=str(video_path) if video_path is not None else None,
                    score=score,
                )
                results.append(ep_rec)
                print(
                    f"[{idx + 1}/{len(cases)}] {case.name} ({sum(case.counts)} objs): "
                    f"full={score['full_success']} comp={score['completed_objects']}/{score['total_objects']} "
                    f"wrong={score['wrong_basket']} sw={len(ctrl.switches)} rec={ctrl.recoveries} "
                    f"steps={steps_run}/{max_steps} ({elapsed_s}s)",
                    flush=True,
                )

            # Aggregate strictly labeled Pi0.5 closed-loop policy metrics
            n_eps = len(results)
            tot_objs = sum(r["score"]["total_objects"] for r in results)
            tot_comp = sum(r["score"]["completed_objects"] for r in results)
            tot_bowls = sum(r["score"]["bowls_total"] for r in results)
            tot_bowls_ok = sum(r["score"]["bowls_ok"] for r in results)
            tot_cups = sum(r["score"]["cups_total"] for r in results)
            tot_cups_ok = sum(r["score"]["cups_ok"] for r in results)

            summary = dict(
                metric_source="pi05_closed_loop_policy",
                checkpoint=str(Path(args.checkpoint).resolve()),
                basket_profile=BASKET_PROFILE,
                suite=args.suite if args.counts is None else "custom",
                mode=args.mode,
                mask_enabled=not args.no_mask,
                n_action_steps=args.n_action_steps,
                pick_horizon=pick_horizon,
                place_horizon=place_horizon,
                tracker=args.tracker,
                ensemble_stride=int(args.ensemble_stride),
                ensemble_decay=float(args.ensemble_decay),
                verify_grip=bool(args.verify_grip),
                stack_clearance=bool(args.stack_clearance),
                risk_dp=bool(args.risk_dp),
                lift_check=bool(args.lift_check),
                tilted_rim=bool(args.tilted_rim),
                first_pass=bool(args.first_pass),
                safety_filter_enabled=bool(args.safety_filter),
                rim_servo=bool(args.rim_servo),
                wrist_rim=bool(args.wrist_rim),
                rim_step=bool(args.rim_step),
                rim_recovery=bool(args.rim_recovery),
                rim_guard=bool(args.rim_guard),
                release_damping=bool(args.release_damping),
                episodes=n_eps,
                full_success_rate=sum(1 for r in results if r["score"]["full_success"]) / n_eps if n_eps else 0.0,
                object_completion_rate=tot_comp / tot_objs if tot_objs else 0.0,
                bowl_completion_rate=tot_bowls_ok / tot_bowls if tot_bowls else None,
                cup_completion_rate=tot_cups_ok / tot_cups if tot_cups else None,
                total_wrong_basket=sum(r["score"]["wrong_basket"] for r in results),
                avg_switches=round(sum(r["switches"] for r in results) / n_eps, 2) if n_eps else 0.0,
                avg_recoveries=round(sum(r["recoveries"] for r in results) / n_eps, 2) if n_eps else 0.0,
                avg_steps=round(sum(r["steps"] for r in results) / n_eps, 1) if n_eps else 0.0,
                wall_time_s=round(time.monotonic() - t_all, 1),
                results=results,
            )
            write_summary_and_report(summary, out_dir)
        finally:
            env.close()
    except BaseException:
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        os._exit(1)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
