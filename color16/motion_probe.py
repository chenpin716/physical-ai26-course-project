"""One-lane simulated expert diagnostic. No evaluation, no training export."""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

from color16.demonstration import ASSETS
from color16.expert import load_expert
from color16.time_budget import BASE_SECONDS, FPS, configure_probe, step_limit
from color16.layout import BASKET_PROFILE, BINS, L, SLOTS


def placement_report(plan, positions):
    """Use local centres and bottoms. Report errors, never an official score."""
    errors = {}
    cups = []
    for transfer in plan:
        cue = transfer.place
        p = positions[cue.uid]
        if not all(math.isfinite(v) for v in p):
            raise ValueError("nonfinite pose")
        if cue.uid.startswith(("white_", "orange_")):
            cups.append(p[:2])
        errors[cue.uid] = dict(
            slot_xy_m=math.dist(SLOTS[cue.slot], p[:2]),
            height_m=p[2] - L.BASKET_FLOOR_Z - cue.level * L.BOWL_STACK_STEP,
            support_xy_m=math.dist(p[:2], positions[cue.target][:2])
            if cue.level
            else None,
        )
    gap = min((math.dist(a, b) for a, b in combinations(cups, 2)), default=None)
    return dict(min_cup_gap_m=gap, errors=errors)


def poses(expert):
    p = expert._positions()
    xy = expert._centres(p, expert._quaternions())
    xyz = p.clone()
    xyz[:, :, :2] = xy
    xyz[:, :, 2] += expert._bottoms
    local = (xyz - expert.env.scene.env_origins[:, None])[0].tolist()
    return {name: local[ASSETS.index(name)] for name in expert.targets[0]}


def stability(expert):
    # Same physical quantities used by the original V2 motion kernel.
    q = expert._quaternions()[0]
    up = (1.0 - 2.0 * q[:, 1:3].square().sum(dim=-1)).tolist()
    speed = expert._velocities()[0].norm(dim=-1).tolist()
    return {
        uid: dict(up=up[i], speed_m_s=speed[i])
        for i, uid in enumerate(ASSETS)
        if uid in expert.targets[0]
    }


def retry_events(buffer, order, retried):
    events = [
        dict(step=step, uid=order[index], phase=phase, grasp_choice=choice)
        for step, (flag, index, phase, choice) in enumerate(buffer.cpu().tolist())
        if flag
    ]
    if bool(events) != retried:
        raise ValueError("inconsistent retry history")
    return events


def probe(env, args, expert):
    import torch
    from PIL import Image
    from color16.cup_trace import CupTrace

    if not math.isclose(env.step_dt, 1 / FPS, rel_tol=1e-5):
        raise ValueError("expected 30 Hz")
    limit = step_limit(env, args.counts, expert.MAX_STEPS)
    obs, _ = env.reset()
    expert.setup(env)
    expert.reset()
    plan = expert.plans[0]
    trace_cups = CupTrace(env, expert.targets[0], limit)
    release = None
    if getattr(args, "trace_release", False):
        from color16.release_trace import ReleaseTrace

        release = ReleaseTrace(env, expert.targets[0], limit)
    out = args.output

    def save(name):
        if getattr(args, "skip_images", False):
            return
        for camera in ("front", "wrist"):
            image = obs["policy"][camera][0].cpu().numpy().astype("uint8")
            Image.fromarray(image).save(out / f"{name}_{camera}.png")

    header = dict(
        basket_profile=BASKET_PROFILE, baskets=BINS, slots=SLOTS,
        seed=args.seed,
        counts=args.counts,
        episode_length_s=limit // FPS,
        source=env.color_layouts[0].poses(),
        order=expert.targets[0],
        initial=poses(expert),
        official=False,
        cup_reach=getattr(expert, "cup_reach", False),
        avoid_neighbor=getattr(expert, "avoid_neighbor", False),
        rim_pick=getattr(expert, "rim_pick", False),
        diagonal_pick=getattr(expert, "diagonal_pick", False),
        orange_hover=getattr(expert, "orange_hover", False),
        bowl_guard=getattr(expert, "bowl_guard", False),
        high_carry=getattr(expert, "high_carry", False),
        crossing_guard=getattr(expert, "crossing_guard", False),
        short_arc=getattr(expert, "short_arc", False),
        wrist_guard=getattr(expert, "wrist_guard", False),
        approach_guard=getattr(expert, "approach_guard", False),
        hover_brake=getattr(expert, "hover_brake", False),
        settle_pick=getattr(expert, "settle_pick", False),
        cup_brake=getattr(expert, "cup_brake", False),
        high_retreat=getattr(expert, "high_retreat", False),
        fourth_only=getattr(expert, "fourth_only", False),
        elbow_lower_rad=float(expert._limits[0, 3, 0]) if getattr(expert, "cup_reach", False) else None,
        align_bases=getattr(expert, "align_bases", False),
        center_bases=getattr(expert, "center_bases", False),
        outer_white_first=getattr(env.cfg, "outer_white_first", False),
        space_white_pair=getattr(env.cfg, "space_white_pair", False),
        white_rightward=getattr(env.cfg, "white_rightward", False),
        full_row_outward=getattr(env.cfg, "full_row_outward", False),
        orange_row_outward=getattr(env.cfg, "orange_row_outward", False),
        travel_weight=getattr(env.cfg, "travel_weight", 0.0),
    )
    (out / "initial.json").write_text(json.dumps(header, indent=2, allow_nan=False))
    raw = None
    if getattr(args, "capture_raw", False):
        from color16.raw_episode import RawEpisode

        raw = RawEpisode(out / "raw", limit)
    # Capture one lane on the device before advance() clears the retry signal.
    retries = None
    if release is not None:
        retries = torch.zeros((limit, 4), dtype=torch.long, device=expert.phase.device)
    screen = None
    if getattr(args, "transfer_detector", None) is not None:
        from color16.transfer_screen import TransferScreen
        screen = TransferScreen(args.transfer_detector, header["initial"])
    previous = None
    start = descent = -1
    with (out / "transitions.jsonl").open("x") as trace:
        for step in range(limit):
            index, phase = int(expert.index[0]), int(expert.phase[0])
            if previous != (index, phase):
                if getattr(args, "reject_poor_pick", False) and release is not None:
                    if phase == 0:
                        start = step
                    elif phase == 1:
                        descent = step
                    elif phase == 3:
                        from color16.pick_quality import reason
                        problem = reason(release, index, start, descent, step, expert.retried[0])
                        if problem:
                            if raw is not None:
                                raw.close(complete=False)
                            raise ValueError(f"stream reject {index=} {step=}: {problem}")
                cue = plan[index].cue(phase)
                data = dict(
                    step=step,
                    index=index,
                    phase=phase,
                    uid=cue.uid,
                    target=cue.target,
                    text=cue.text,
                    poses=poses(expert),
                )
                if screen is not None:
                    try:
                        screen.transition(data, raw, bool(expert.retried[0]), float(expert.drift[0]))
                    except ValueError as exc:
                        raw.close(complete=False)
                        raise ValueError(f"stream reject {index=} {step=}: {exc}") from exc
                print(json.dumps(data, allow_nan=False), file=trace, flush=True)
                save(f"{step:04d}")
                previous = index, phase
            action = expert.get_action(env)
            if not torch.isfinite(action).all():
                raise ValueError("invalid expert action")
            if release is not None:
                release.before_action(index, phase, expert.debug_pose_target[0])
            if raw is not None:
                raw.append(step, obs["policy"], action)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated.any() or truncated.any():
                if raw is not None:
                    raw.close(complete=False)
                if release is not None:
                    release.save(out, reset=True)
                trace_cups.save(out)  # Exclude the first frame of the auto-reset scene.
                failure = dict(
                    steps=step + 1,
                    timeout=bool(truncated.any()),
                    terminated=bool(terminated.any()),
                    episode_length_s=limit // FPS,
                    index=index,
                    phase=phase,
                    official=False,
                )
                (out / "interrupted.json").write_text(json.dumps(failure, indent=2))
                raise RuntimeError(
                    f"env reset at step {step + 1}; discard reset observation"
                )
            trace_cups.after_action(index, phase)
            if retries is not None:
                retries[step].copy_(torch.stack((
                    expert._retry[0].long(), expert.index[0], expert.phase[0], expert._grasp_choice[0]
                )))
            expert.advance()
            if expert.is_episode_done:
                break
    trace_cups.save(out)
    if release is not None:
        release.save(out)
    if raw is not None:
        raw.close(complete=expert.is_episode_done and int(expert.failure_phase[0]) == -1)
    save("end")
    final = poses(expert)
    report = dict(
        retry_events=retry_events(retries[:step + 1], expert.targets[0], bool(expert.retried[0]))
        if retries is not None else None,
        steps=step + 1,
        episode_length_s=limit // FPS,
        elapsed_s=(step + 1) / FPS,
        exceeded_90s=step + 1 > BASE_SECONDS * FPS,
        final=final,
        stability=stability(expert),
        expert_done=expert.is_episode_done,
        failure_phase=int(expert.failure_phase[0]),
        failure_hand=expert.failure_hand[0].tolist(),
        failure_error=expert.failure_error[0].tolist(),
        release_error=expert.debug_release_error[0].tolist(),
        retry=bool(expert.retried[0]),
        max_finished_cup_drift_m=float(expert.drift[0]),
        **placement_report(plan, final),
    )
    (out / "diagnostic.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if not report["expert_done"] or report["failure_phase"] != -1:
        raise RuntimeError("expert incomplete; inspect diagnostic.json")


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--counts",
        type=int,
        nargs=4,
        required=True,
        metavar=("BLACK", "GRAY", "ORANGE", "WHITE"),
    )
    parser.add_argument("--capture-raw", action="store_true")
    parser.add_argument("--cup-reach", action="store_true")
    parser.add_argument("--avoid-neighbor", action="store_true")
    parser.add_argument("--floor-guard", action="store_true")
    parser.add_argument("--rim-pick", action="store_true")
    parser.add_argument("--diagonal-pick", action="store_true")
    parser.add_argument("--orange-hover", action="store_true")
    parser.add_argument("--bowl-damping", action="store_true")
    parser.add_argument("--bowl-guard", action="store_true")
    parser.add_argument("--high-carry", action="store_true")
    parser.add_argument("--crossing-guard", action="store_true")
    parser.add_argument("--short-arc", action="store_true")
    parser.add_argument("--wrist-guard", action="store_true")
    parser.add_argument("--approach-guard", action="store_true")
    parser.add_argument("--hover-brake", action="store_true")
    parser.add_argument("--settle-pick", action="store_true")
    parser.add_argument("--cup-brake", action="store_true")
    parser.add_argument("--high-retreat", action="store_true")
    parser.add_argument("--fourth-only", action="store_true")
    parser.add_argument("--align-bases", action="store_true")
    parser.add_argument("--trace-release", action="store_true")
    parser.add_argument("--center-bases", action="store_true")
    parser.add_argument("--outer-white-first", action="store_true")
    parser.add_argument("--space-white-pair", action="store_true")
    parser.add_argument("--white-rightward", action="store_true")
    parser.add_argument("--full-row-outward", action="store_true")
    parser.add_argument("--orange-row-outward", action="store_true")
    parser.add_argument("--travel-weight", type=float, default=0.0)
    parser.add_argument("--source-stacks", type=json.loads, help="e.g. [[2,1,1],[1,1]]")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if (
        not args.enable_cameras
        or not sum(args.counts)
        or any(n < 0 or n > 4 for n in args.counts)
    ):
        parser.error("enable cameras and select 1–16 objects, at most four per colour")
    args.output.mkdir(parents=True, exist_ok=False)
    launcher = AppLauncher(args)
    try:
        import gymnasium as gym
        import torch
        from color16.scene import TASK_ID, ColorCfg

        cfg = ColorCfg()
        cfg.scene.num_envs = 1
        cfg.seed = args.seed
        cfg.recorders = None
        cfg.use_joint_position_actions()
        # Refresh RGB after reset. No extra simulation step or change to the horizon.
        cfg.num_rerenders_on_reset = 2
        cfg.source_stacks = args.source_stacks
        cfg.outer_white_first = args.outer_white_first
        cfg.space_white_pair = args.space_white_pair
        cfg.white_rightward = args.white_rightward
        cfg.full_row_outward = args.full_row_outward
        cfg.orange_row_outward = args.orange_row_outward
        cfg.travel_weight = args.travel_weight
        configure_probe(cfg, args.counts)
        env = gym.make(TASK_ID, cfg=cfg).unwrapped
        try:
            with torch.inference_mode():
                expert = load_expert()()
                expert.cup_reach = args.cup_reach
                expert.avoid_neighbor = args.avoid_neighbor
                expert.floor_guard = args.floor_guard
                expert.rim_pick = args.rim_pick
                expert.diagonal_pick = args.diagonal_pick
                expert.settle_pick = args.settle_pick
                expert.orange_hover = args.orange_hover
                expert.bowl_damping = args.bowl_damping
                expert.bowl_guard = args.bowl_guard
                expert.high_carry = args.high_carry
                expert.crossing_guard = args.crossing_guard
                expert.short_arc = args.short_arc
                expert.wrist_guard = args.wrist_guard
                expert.approach_guard = args.approach_guard
                expert.hover_brake = args.hover_brake
                expert.cup_brake = (
                    args.cup_brake or args.settle_pick or args.hover_brake
                    or args.orange_hover or args.bowl_damping
                )
                expert.high_retreat = args.high_retreat
                expert.fourth_only = args.fourth_only
                expert.align_bases = args.align_bases
                expert.center_bases = args.center_bases
                probe(env, args, expert)
        finally:
            env.close()
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
