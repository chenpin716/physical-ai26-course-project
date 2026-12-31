"""Adv simulation only. No actions depend on any scene object or its pose."""

import argparse
import json
import os
from pathlib import Path

from . import ADV45
from .preview import stacks

SEEDS = {1: (121701, 121702), 2: (121703, 121704), 3: (121705, 121706)}
SIZES = ((1, 0, 1, 0), (2, 2, 2, 2), (3, 3, 3, 3), (4, 4, 4, 4))
PHASES = ("before", "right", "middle", "left", "after")


def trials(revision=1):
    for seed in SEEDS[revision]:
        for i, counts in enumerate(SIZES):
            yield dict(seed=seed, counts=list(counts), stacks=stacks(i))


def trajectory(revision=1):
    import numpy as np
    from hybrid.motion import Box, STEP, blend, clear, ik, scene_boxes

    home = np.array([0, -np.pi / 4, 0, -3 * np.pi / 4, 0, np.pi / 2, np.pi / 4])
    # Cover the full source area to 0.89 m, including an extra height allowance.
    obstacles = [
        *scene_boxes([], {}),
        Box((7, 3, 0.79), (0.55, 0.15, 0.1), "tableware"),
    ]
    if revision not in SEEDS:
        raise ValueError("unknown sweep revision")
    height = 0.956 if revision >= 2 else 0.931
    goals = [ik(home, [x, 3.12, height], np.pi / 2, 0.105) for x in (6.755, 7.0, 7.245)]
    commands = [home] * 90
    ticks = [len(commands) - 1]
    for pose in [*goals, home]:
        curve = blend(commands[-1], pose)
        if revision >= 2:
            # Limit abrupt turns, then allow the position controller to settle.
            a, b = curve[:-1], curve[1:]
            curve = np.stack([a, (a + b) / 2], axis=1).reshape(-1, 7)
            curve = np.vstack((curve, pose))
        commands.extend(curve[1:])
        commands.extend([pose] * (65 if revision >= 2 else 25))
        ticks.append(len(commands) - 1)
    path = np.asarray(commands)
    if np.max(abs(np.diff(path, axis=0))) > STEP or not clear(path, obstacles):
        raise ValueError("unsafe preview sweep")
    return dict(revision=revision, q=path.tolist(), ticks=ticks)


def capture(root):
    import gymnasium as gym
    import torch
    import numpy as np
    import cv2
    from color16.scene import TASK_ID, ColorCfg
    from color16.layout import BASKET_PROFILE
    from .adv45 import configure

    if BASKET_PROFILE != "farther":
        raise ValueError("unexpected baskets")
    path = json.loads((root / "path.json").read_text())
    cfg = ColorCfg()
    cfg.scene.num_envs = 1
    revision = path["revision"]
    cfg.seed = SEEDS[revision][0]
    cfg.recorders = None
    cfg.use_joint_position_actions()
    cfg.num_rerenders_on_reset = 2
    cfg = configure(cfg, TASK_ID)
    env = gym.make(TASK_ID, cfg=cfg).unwrapped
    out = root / "sweep"
    try:
        out.mkdir()
        with torch.inference_mode():
            q = torch.tensor(path["q"], dtype=torch.float32, device=env.device)
            actions = torch.cat((q, torch.ones_like(q[:, :1])), dim=1)
            for i, trial in enumerate(trials(revision)):
                folder = out / str(i)
                folder.mkdir()
                env.cfg.seed = trial["seed"]
                env.cfg.color_counts = tuple(trial["counts"])
                env.cfg.source_stacks = trial["stacks"]
                env.reset()
                robot = env.scene["robot"]
                if float((robot.data.joint_pos[0, :7] - q[0]).abs().max()) > 0.01:
                    raise RuntimeError("unexpected starting joints")
                states = []
                fingers = []
                for tick, action in enumerate(actions):
                    obs, _, term, trunc, _ = env.step(action[None])
                    if bool((term | trunc).any()):
                        raise RuntimeError("unexpected reset")
                    if tick < path["ticks"][0]:
                        continue
                    state = robot.data.joint_pos[0, :9].cpu().tolist()
                    states.append(state[:7])
                    fingers.append(state[7:])
                    if revision == 3 and tick not in path["ticks"]:
                        # Keep all proprioception but only the five paired RGB views.
                        continue
                    keys = ("front", "wrist") if tick in path["ticks"] else ("front",)
                    for key in keys:
                        img = obs["policy"][key][0].cpu().numpy()
                        if img.shape != (480, 640, 3) or img.dtype != np.uint8:
                            raise ValueError("bad camera frame")
                        if not cv2.imwrite(
                            str(folder / f"{tick}_{key}.png"),
                            img[:, :, ::-1],
                            [cv2.IMWRITE_PNG_COMPRESSION, 1],
                        ):
                            raise OSError("failed to save frame")
                (folder / "joints.json").write_text(json.dumps(states))
                (folder / "fingers.json").write_text(json.dumps(fingers))
                print(i, trial, len(states), flush=True)
        offset = cfg.scene.front.offset
        meta = dict(
            profile=ADV45,
            training_ready=False,
            position=offset.pos,
            rotation=offset.rot,
            convention=offset.convention,
            revision=revision,
            scenes=list(trials(revision)),
            ticks=path["ticks"],
            step_dt=env.step_dt,
        )
        (out / "camera.json").write_text(json.dumps(meta, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    if os.environ.get("EXPCTL_STAGE") == "cpu-preflight":
        parser.add_argument("--revision", type=int, choices=tuple(SEEDS), required=True)
        args = parser.parse_args()
        with (args.root / "path.json").open("x") as f:
            json.dump(trajectory(args.revision), f)
    elif os.environ.get("EXPCTL_STAGE") == "adv45-sweep":
        from isaaclab.app import AppLauncher

        AppLauncher.add_app_launcher_args(parser)
        args = parser.parse_args()
        if not args.enable_cameras:
            parser.error("preview needs cameras")
        launcher = AppLauncher(args)
        try:
            capture(args.root)
        finally:
            launcher.app.close()
    else:
        parser.error("requires a dedicated expctl stage")
