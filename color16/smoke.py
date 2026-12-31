"""Isaac-only Color16 stability test. No trained policy or official evaluation."""

import argparse
import json
from pathlib import Path
from isaaclab.app import AppLauncher


def run(args):
    import gymnasium as gym
    import torch
    from PIL import Image
    from color16.scene import TASK_ID, ColorCfg, L

    cfg = ColorCfg()
    cfg.scene.num_envs = 2
    cfg.seed = 42
    cfg.recorders = None
    cfg.use_joint_position_actions()
    env = gym.make(TASK_ID, cfg=cfg).unwrapped
    results = []
    try:
        with torch.inference_mode():
            for r, counts in enumerate(((4, 4, 4, 4), (1, 1, 4, 4), (0, 4, 3, 0))):
                env.cfg.color_counts = counts
                env.reset()
                robot = env.scene["robot"]
                hold = torch.cat(
                    [
                        robot.data.joint_pos[:, :7],
                        torch.ones(env.num_envs, 1, device=env.device),
                    ],
                    1,
                )
                for _ in range(90):
                    obs, *_ = env.step(hold)
                for e, layout in enumerate(env.color_layouts):
                    assert len(layout.items()) == sum(counts)
                    drift = {}
                    heights = {}
                    for uid, pose in layout.poses().items():
                        data = env.scene[uid].data
                        p = data.root_pos_w[e] - env.scene.env_origins[e]
                        drift[uid] = float(
                            torch.linalg.vector_norm(p - p.new_tensor(pose[:3]))
                        )
                        heights[uid] = float(p[2])
                    errors = [
                        abs(heights[hi] - heights[lo] - L.BOWL_STACK_STEP)
                        for o, _, _ in layout.rows
                        for lo, hi in zip(o.names, o.names[1:])
                    ]
                    ok = max(drift.values()) <= 0.010 and max(errors, default=0) < 0.012
                    results.append(
                        dict(
                            counts=counts,
                            env=e,
                            drift_m=drift,
                            stack_errors_m=errors,
                            ok=ok,
                        )
                    )
                    for camera in ("front", "wrist"):
                        image = obs["policy"][camera][e].cpu().numpy().astype("uint8")
                        Image.fromarray(image).save(
                            args.output / f"{r}_{e}_{camera}.png"
                        )
        (args.output / "report.json").write_text(json.dumps(results, indent=2))
        if not all(x["ok"] for x in results):
            raise RuntimeError("unstable scene; inspect report.json")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    launcher = AppLauncher(args)
    try:
        run(args)
    finally:
        launcher.app.close()
