"""Adv camera review only. For authorized expctl jobs after GPU release."""

import argparse
import json
import os
from pathlib import Path


COUNTS = ((1, 0, 1, 0), (2, 2, 2, 2), (4, 4, 4, 4))


def stacks(index):
    if index == 1:
        return {"columns": [["black", "gray"], ["gray", "black"]]}
    return None


def capture(args):
    from PIL import Image
    import gymnasium as gym
    import torch
    from color16.scene import TASK_ID, ColorCfg
    from color16.layout import BASKET_PROFILE
    from camera.adv45 import configure
    from camera import ADV45, BASE

    if BASKET_PROFILE != "farther":
        raise ValueError("expected farther baskets")
    cfg = ColorCfg()
    cfg.scene.num_envs = 1
    cfg.seed = args.seed
    cfg.recorders = None
    cfg.use_joint_position_actions()
    cfg.num_rerenders_on_reset = 2
    if args.view == ADV45:
        cfg = configure(cfg, TASK_ID)
    elif args.view != BASE:
        raise ValueError("unknown view")
    args.out.mkdir(parents=True, exist_ok=False)
    env = gym.make(TASK_ID, cfg=cfg).unwrapped
    try:
        with torch.inference_mode():
            scenes = []
            for index, counts in enumerate(COUNTS):
                env.cfg.color_counts = counts
                env.cfg.source_stacks = stacks(index)
                env.reset()
                # Hold only the simulated arm. Do not inspect any object state.
                q = env.scene["robot"].data.joint_pos[:, :7].clone()
                hold = torch.cat((q, torch.ones_like(q[:, :1])), dim=1)
                for _ in range(90):
                    obs, _, terminated, truncated, _ = env.step(hold)
                    if bool((terminated | truncated).any()):
                        raise RuntimeError("unexpected reset during preview")
                joints = env.scene["robot"].data.joint_pos[0, :7].cpu().tolist()
                scenes.append(dict(counts=counts, stacks=stacks(index), joints=joints))
                for view in ("front", "wrist"):
                    rgb = obs["policy"][view][0].cpu().numpy()
                    if rgb.shape != (480, 640, 3) or rgb.dtype.name != "uint8":
                        raise ValueError("unexpected camera frame")
                    Image.fromarray(rgb).save(args.out / f"{index}_{view}.png")
        offset = cfg.scene.front.offset
        (args.out / "camera.json").write_text(
            json.dumps(
                dict(
                    profile=args.view,
                    seed=args.seed,
                    scenes=scenes,
                    position=offset.pos,
                    rotation=offset.rot,
                    convention=offset.convention,
                    training_ready=False,
                ),
                indent=2,
            )
        )
    finally:
        env.close()


if __name__ == "__main__":
    from isaaclab.app import AppLauncher
    from camera import ADV45, BASE

    parser = argparse.ArgumentParser()
    parser.add_argument("--view", choices=(BASE, ADV45), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    if os.environ.get("EXPCTL_STAGE") != args.view:
        parser.error("preview requires a dedicated expctl stage")
    if not args.enable_cameras:
        parser.error("requires --enable_cameras")
    launcher = AppLauncher(args)
    try:
        capture(args)
    finally:
        launcher.app.close()
