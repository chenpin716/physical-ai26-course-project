"""One Adv45 collection rehearsal. No policy or evaluator is loaded here."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

COUNTS = (4, 4, 4, 4)
# Successful 2026-12-14 floor-brake demonstration. Leave layout sampling alone.
MOTION = (
    "align_bases center_bases cup_reach cup_brake settle_pick hover_brake "
    "approach_guard wrist_guard crossing_guard high_carry bowl_guard orange_hover "
    "short_arc diagonal_pick rim_pick avoid_neighbor floor_guard bowl_damping fourth_only"
).split()
SLOTS = ("outer_white_first", "orange_row_outward", "white_rightward")
TEXT = {
    "Pick the bowl.",
    "Place the bowl.",
    "Stack the bowl.",
    "Pick the cup.",
    "Place the cup.",
}


def observation(policy):
    """No generic dictionary export. Never pass the scene to the image pipeline."""
    import numpy as np

    data = {}
    for name, shape, dtype in (
        ("front", (480, 640, 3), np.uint8),
        ("wrist", (480, 640, 3), np.uint8),
        ("joint_pos", (9,), np.float32),
    ):
        x = policy[name]
        if tuple(x.shape) != (1, *shape):
            raise ValueError("unexpected batch " + name)
        value = x[0].detach().cpu().numpy()
        if value.dtype != dtype or (
            name == "joint_pos" and not np.isfinite(value).all()
        ):
            raise ValueError("invalid " + name)
        data[name] = np.ascontiguousarray(value).copy()
    return data


def record(env, expert, folder, streams, limit, *, capture=None, counts=COUNTS):
    import numpy as np
    from PIL import Image
    from color16.time_budget import FPS

    if abs(env.step_dt - 1 / FPS) > 1e-6 or env.num_envs != 1:
        raise ValueError("invalid demonstration environment")
    obs, _ = env.reset()
    expert.setup(env)
    expert.reset()
    plan = expert.plans[0]
    if len(plan) != sum(counts):
        raise ValueError("unexpected demonstration length")
    rgb = folder / "clean"
    rgb.mkdir()
    q, actions, events, retries = [], [], [], []
    completed = 0
    reason = "time limit"
    last = None
    for tick in range(limit - 1):
        index, phase = int(expert.index[0]), int(expert.phase[0])
        text = plan[index].cue(phase).text
        if text not in TEXT:
            raise ValueError("unexpected fine instruction")
        # Independent streams: pre-action RGB + proprioception; teacher controls
        # and phase labels stay outside the image-only directory.
        clean = observation(obs["policy"])
        action = expert.get_action(env)
        a = action.detach().cpu().numpy().copy()
        if a.shape != (1, 8) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError("invalid teacher command")
        if (index, phase) != last:
            events.append(dict(frame=tick, index=index, phase=phase, text=text))
            last = index, phase
            if phase == 0:
                print("transfer", index + 1, "frame", tick, flush=True)
        if bool(expert._retry[0]):
            retries.append(tick)
        if capture is not None:
            if env.tick != tick or len(expert.decisions) != index + 1:
                raise ValueError("camera or decision out of step")
            capture.append(
                tick,
                index,
                phase,
                text,
                clean,
                a[0],
                expert.decisions[-1],
                expert.proposal,
            )
        for view, stream in streams.items():
            stream.write(clean[view].tobytes())
        if tick % 240 == 0:
            Image.fromarray(clean["front"]).save(rgb / f"{tick:05}.png")
        q.append(clean["joint_pos"])
        actions.append(a[0])
        obs, _, term, trunc, _ = env.step(action)
        if bool((term | trunc).any()):
            raise RuntimeError("unexpected reset")
        expert.advance()
        if expert.is_episode_done:
            failed = int(expert.failure_phase[0])
            if failed == -1:
                completed = len(plan)
                reason = "teacher finished, RGB review required"
            else:
                reason = f"teacher stopped in phase {failed}"
            break
        completed = int(expert.index[0])
    end = observation(obs["policy"])
    for view in ("front", "wrist") if capture is not None else streams:
        Image.fromarray(end[view]).save(rgb / f"end_{view}.png")
    np.savez_compressed(
        folder / "actions.npz",
        q=np.stack(q),
        action=np.stack(actions),
        final_q=end["joint_pos"],
    )
    return dict(
        steps=len(q),
        fps=FPS,
        limit=limit,
        teacher_transfers=completed,
        status=reason,
        retry_frames=retries,
        phases=events,
        training_ready=False,
        official=False,
        scope="privileged collection rehearsal only; no policy evaluation",
    )


def simulate(args):
    import gymnasium as gym
    import torch
    from color16.scene import TASK_ID, ColorCfg
    from color16.time_budget import configure_probe, step_limit
    from color16.layout import BASKET_PROFILE
    from color16.expert import load_expert
    from camera.adv45 import configure
    from camera.table_demo import stream, VIEWS

    if TASK_ID != "Diagnostic-Color16-Scene-v0" or BASKET_PROFILE != "farther":
        raise ValueError("wrong scene")
    args.out.mkdir()
    cfg = ColorCfg()
    cfg.scene.num_envs = 1
    cfg.seed = args.seed
    cfg.recorders = None
    cfg.use_joint_position_actions()
    cfg.num_rerenders_on_reset = 2
    for key in SLOTS:
        setattr(cfg, key, True)
    cfg.travel_weight = 0.0
    configure_probe(cfg, COUNTS)
    env = gym.make(TASK_ID, cfg=configure(cfg, TASK_ID)).unwrapped
    try:
        with torch.inference_mode(), ExitStack() as stack:
            expert = load_expert()()
            for key in MOTION:
                setattr(expert, key, True)
            limit = step_limit(env, COUNTS, expert.MAX_STEPS)
            streams = {
                k: stack.enter_context(stream(args.out / f"{k}.mp4")) for k in VIEWS
            }
            result = record(env, expert, args.out, streams, limit)
        result.update(seed=args.seed, counts=COUNTS, motion=MOTION, slot_options=SLOTS)
        (args.out / "result.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
        print(
            result["status"], result["teacher_transfers"], result["steps"], flush=True
        )
    finally:
        env.close()


if __name__ == "__main__":
    if os.environ.get("EXPCTL_STAGE") != "adv45-collection-rehearsal":
        raise SystemExit("requires the dedicated expctl collection rehearsal stage")
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if not args.headless or not args.enable_cameras:
        p.error("requires headless simulation with cameras")
    launcher = AppLauncher(args)
    try:
        simulate(args)
    finally:
        launcher.app.close()
