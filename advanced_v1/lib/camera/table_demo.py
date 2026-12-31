"""Uncut Color16 Adv45 simulation review, separate from training/export."""

import argparse
from contextlib import closing, contextmanager, ExitStack
import json
import os
from pathlib import Path
import subprocess

from . import ADV45

VIEWS = ("front", "wrist")


@contextmanager
def stream(path):
    cmd = [
        "/usr/bin/ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "640x480",
        "-r",
        "30",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        try:
            yield process.stdin
        finally:
            process.stdin.close()
            if process.wait(timeout=30):
                raise RuntimeError("video encoder failed")


def run(env, worker, out, result, streams):
    import cv2
    import numpy as np
    import torch
    from collections import deque
    from hybrid.control import GRIP, Leg, select_transfer
    from hybrid.motion import STEP, clear, scene_boxes, route
    from hybrid.vision import Perception, Reobserve
    from .adv45 import check_arm
    from .compact import shorten, carry_obstacles
    from .pace import schedule
    from .online import drive, RimWatch, NoRoute, shortest
    from .fusion_review import Recorder
    from .table_checks import (
        HOME,
        SourceMasks,
        bowl_handoff,
        cup_handoff,
        inventory,
        verify_removal,
        slot_evidence,
    )

    if abs(env.step_dt - 1 / 30) > 1e-6:
        raise ValueError("unexpected frame rate")
    steps = result["steps"]
    history = deque(maxlen=6)
    robot = env.scene["robot"]
    images = {}
    limit = result["limit"]
    recorder = Recorder(worker)
    source = SourceMasks(recorder)
    sensor = Perception(source, None, 4, profile=ADV45)
    result.update(calls=recorder.calls, excluded=source.excluded)
    placed, slots = {}, {}
    obs_id = 0

    def step(target, grip, phase):
        if len(steps) + 1 >= limit:
            raise Reobserve("time limit")
        action = torch.tensor(
            np.r_[target, grip], dtype=torch.float32, device=env.device
        )
        obs, _, term, trunc, _ = env.step(action[None])
        if bool((term | trunc).any()):
            raise RuntimeError("unexpected episode reset")
        state = robot.data.joint_pos[0, :9].cpu().numpy().copy()
        if not np.isfinite(state).all():
            raise RuntimeError("invalid robot state")
        for key in VIEWS:
            rgb = obs["policy"][key][0].cpu().numpy().copy()
            if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                raise ValueError("invalid native RGB")
            streams[key].write(rgb.tobytes())
            images[key] = rgb
        history.append(images["front"])
        steps.append(dict(phase=phase, q=state.tolist(), action=action.tolist()))
        return state

    def save(name):
        for key, rgb in images.items():
            if not cv2.imwrite(str(out / f"{name}_{key}.png"), rgb[:, :, ::-1]):
                raise OSError("cannot save frame")

    def scan(state, occupied):
        nonlocal obs_id
        if (obs_id == 0 and max(abs(state[:7] - HOME)) > 0.01) or state[
            7:
        ].sum() < GRIP.grip_open_min_m:
            raise Reobserve("invalid scan pose")
        check_arm(state[:7])
        save(f"scan{obs_id:02}")
        source.slots = occupied
        tick = len(steps)
        row = dict(frame=tick - 1, call=len(recorder.calls))
        result["scans"].append(row)
        try:
            targets = sensor.scan_table(
                history[-1], state[:7], tick, occupied, lambda: len(steps)
            )
        finally:
            np.savez_compressed(out / "raw_sam.npz", **recorder.masks)
        row["targets"] = [
            dict(
                uid=t.uid,
                color=t.color,
                level=int(t.est_level),
                xy=[float(t.est_x), float(t.est_y)],
                pickable=bool(t.pickable),
            )
            for t in targets
        ]
        print("scan", obs_id, tick, inventory(targets), flush=True)
        obs_id += 1
        return targets

    env.reset()
    for _ in range(60):
        state = step(HOME, 1, "settle")
    targets = scan(state, slots)
    # Known diagnostic size is only a completeness veto. No invisible items are added.
    n = result["per_color"]
    if inventory(targets) != {c: n for c in ("orange", "white", "black", "gray")}:
        raise Reobserve("incomplete initial scan")

    deferred = set()
    while sum(map(len, placed.values())) < 4 * n:
        i = len(result["transfers"])
        before = history[-1]
        decision = {}
        ep, plan, blocked = select_transfer(
            targets,
            state[:7],
            len(steps),
            placed,
            slots,
            compact=True,
            trace=decision,
            defer=deferred,
        )
        c = plan.place
        color = c.slot.split("/")[1]
        pending = {k: list(v) for k, v in slots.items()}
        pending.setdefault(color, []).append(c.slot)
        row = dict(
            first=len(steps),
            uid=c.uid,
            color=color,
            slot=c.slot,
            level=c.level,
            pick=ep.cue().text,
            place=c.text,
            yaw=float(plan.yaw),
            choice=int(plan.pick.choice),
            deferred=blocked,
            decision=decision,
            ends={},
            confirmed=False,
            limited=[],
            extra_hold={},
            turn_correction=0.0,
            rgb_motion=[],
        )
        result["transfers"].append(row)
        guide = plan.pick.render(before, len(steps), ep.cue())
        if not cv2.imwrite(str(out / f"{i:02}_guide.png"), guide[:, :, ::-1]):
            raise OSError("cannot save guide")
        inbound = scene_boxes(targets, slots, compact=True)
        outbound = scene_boxes(targets, pending, compact=True)
        start = state[:7]
        source_item = next(t for t in targets if t.uid == c.uid)
        watch = RimWatch(before, targets, c.uid, row["rgb_motion"])

        def monitor(boxes):
            watch.update(history[-1], len(steps) - 1)
            return watch.apply(boxes)

        corridor = carry_obstacles(inbound, source_item)
        plan = shorten(plan, start, inbound, outbound, corridor=corridor)
        legs = plan.legs
        end = legs[-1].path[-1]
        if not clear(end, outbound):
            raise Reobserve("withdrawal blocked")
        try:
            check_arm(end)
        except Reobserve:
            legs += (Leg("home", route(end, HOME, outbound), 1, None),)
        obstacles = [
            {"approach": inbound, "home": outbound, "carry": corridor}.get(
                leg.name, plan.boxes
            )
            for leg in legs
        ]
        motion = list(schedule(start, legs, obstacles))
        row["planned_ticks"] = sum(len(s) for _, _, s in motion)
        if len(steps) + row["planned_ticks"] >= limit:
            raise Reobserve("insufficient time for complete transfer")

        def contact_entry():
            if source_item.est_level != 0:
                return False
            lift, obstacles, path = motion[3]
            check = cup_handoff if source_item.kind == "cup" else bowl_handoff
            entry = check(
                motion[2][2][-1], [s["q"] for s in steps[-4:]], lift, path, obstacles
            )
            if entry is None:
                return False
            row["lift_entry"] = entry
            return True

        def execute(leg, boxes, samples, tail):
            nonlocal state
            name = leg.name
            row["extra_hold"][name] = 0
            for j, target, peak, live in drive(
                leg,
                samples,
                boxes,
                steps,
                row,
                plan,
                contact_entry,
                monitor,
                lambda: limit - len(steps) - tail,
            ):
                if peak is not None:
                    row["limited"].append(
                        dict(frame=len(steps), phase=name, sample=j, requested=peak)
                    )
                prev = state
                if max(abs(target - prev[:7])) > STEP + 0.002:
                    raise Reobserve("tracking deviation " + name)
                if not clear(np.vstack((prev[:7], target)), live, leg.load):
                    raise Reobserve("command sweep blocked " + name)
                state = step(target, leg.grip, name)
                if max(abs(state[:7] - prev[:7])) > STEP or not clear(
                    np.vstack((prev[:7], state[:7])), live, leg.load
                ):
                    raise Reobserve("measured sweep blocked " + name)
                width = float(state[7:].sum())
                if name in ("approach", "align", "retreat", "home") or (
                    name == "release" and j >= len(samples) - 4
                ):
                    if width < GRIP.grip_open_min_m:
                        raise Reobserve("not open " + name)
                if leg.load or (name == "close" and j >= len(samples) - 4):
                    if not GRIP.grip_empty_min_m < width < GRIP.grip_closed_max_m:
                        raise Reobserve("unstable grasp " + name)
            return float(state[7:].sum())

        tail = row["planned_ticks"]
        for leg, boxes, samples in motion:
            tail -= len(samples)
            if leg.name == "lift" and "lift_entry" in row:
                samples = samples[row["lift_entry"]["index"] :]
            name = leg.name
            try:
                width = execute(leg, boxes, samples, tail)
            except NoRoute as exc:
                # Only withdraw an empty, stationary hand. Keep the failed
                # object in the obstacle map and re-observe before reordering.
                if (
                    name not in ("approach", "align")
                    or deferred
                    or len(targets) < 2
                    or state[7:].sum() < GRIP.grip_open_min_m
                    or max(abs(state[:7] - steps[-2]["q"][:7])) > 0.0015
                ):
                    raise
                home = Leg("home", HOME[None], 1, None)
                route_name, back, _ = shortest(
                    state[:7], home.path, home, monitor(inbound), plan.yaw, plan.offset
                )
                row["withdrawal"] = dict(reason=str(exc), route=route_name)
                execute(home, inbound, back, 0)
                fresh = scan(state, slots)
                if inventory(fresh) != inventory(targets):
                    raise Reobserve("changed inventory during withdrawal")
                deferred = {
                    t.uid
                    for t in fresh
                    if t.color == source_item.color
                    and np.hypot(
                        t.est_x - source_item.est_x, t.est_y - source_item.est_y
                    )
                    < 0.04
                }
                if len(deferred) != 1:
                    raise Reobserve("ambiguous deferred target")
                targets = fresh
                break
            row["ends"][name] = len(steps) - 1
            print(i, color, name, len(steps), round(width, 5), flush=True)
            if name in ("close", "lift", "lower", "release", "retreat"):
                save(f"{i:02}_{name}")
            if name == "lift":
                ep.confirm_pick(c.uid)
                if ep.cue() != c:
                    raise Reobserve("changed reservation")
        if "withdrawal" in row:
            continue
        deferred = set()
        row["evidence"] = slot_evidence(before, history[0], history[-1], c)
        after = scan(state, pending)
        verify_removal(targets, after, c.uid)
        if not row["evidence"]["stable"]:
            raise Reobserve("destination RGB inconclusive")
        ep.confirm_place(c.uid, c.slot, c.level, True)
        placed, slots, targets = ep.placed, pending, after
        row["confirmed"] = True
        (out / "progress.json").write_text(json.dumps(result, allow_nan=False))
    if targets or sum(map(len, placed.values())) != 4 * n:
        raise Reobserve("remaining tableware")
    result["status"] = "empty scan, visual review required"


def simulate(args):
    import gymnasium as gym
    import torch
    from color16.scene import TASK_ID, ColorCfg
    from color16.layout import BASKET_PROFILE
    from color16.time_budget import configure_probe, step_limit
    from foodcourt_v2.sam31_worker import Sam31Process
    from hybrid.motion import Blocked
    from hybrid.vision import Reobserve
    from .adv45 import configure

    if BASKET_PROFILE != "farther":
        raise ValueError("unexpected baskets")
    cfg = ColorCfg()
    cfg.scene.num_envs = 1
    cfg.seed = args.seed
    cfg.recorders = None
    cfg.use_joint_position_actions()
    cfg.num_rerenders_on_reset = 2
    counts = (args.per_color,) * 4
    configure_probe(cfg, counts)
    env = gym.make(TASK_ID, cfg=configure(cfg, TASK_ID)).unwrapped
    try:
        args.out.mkdir()
        result = dict(
            seed=args.seed,
            per_color=args.per_color,
            training_ready=False,
            scope="Color16 Adv45 demonstration FSM",
            limit=step_limit(env, counts, env.max_episode_length),
            status="attempting",
            steps=[],
            scans=[],
            transfers=[],
        )
        with (
            closing(Sam31Process(args.worker, args.checkpoint)) as worker,
            torch.inference_mode(),
            ExitStack() as stack,
        ):
            streams = {
                k: stack.enter_context(stream(args.out / f"{k}.mp4")) for k in VIEWS
            }
            try:
                run(env, worker, args.out, result, streams)
            except (Reobserve, Blocked) as exc:
                result.update(status="stopped", reason=str(exc))
        print(result["status"], result.get("reason", ""), flush=True)
        (args.out / "result.json").write_text(json.dumps(result, allow_nan=False))
    finally:
        env.close()


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    for key in ("worker", "out", "checkpoint"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--per-color", type=int, choices=(1, 2, 3, 4), required=True)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if (
        os.environ.get("EXPCTL_STAGE") != "adv45-table"
        or not args.enable_cameras
        or not args.headless
    ):
        p.error("requires isolated headless simulation")
    launcher = AppLauncher(args)
    try:
        simulate(args)
    finally:
        launcher.app.close()
