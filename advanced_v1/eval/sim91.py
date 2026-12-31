"""Independent course simulator. Send only live RGB and joint observations during play."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import socket

import numpy as np
from connected.horizon import read, receive, signal, SHAPE, SIZE

HERE = Path(__file__).resolve().parent
SEED = 2260001


def panel():
    from color16.layout import sample, BASKET_PROFILE
    from scale.plan import layout_hash

    rows = json.loads((HERE / "panels" / "single16_panel.json").read_text())["development"]
    if (
        BASKET_PROFILE != "farther"
        or len(rows) != 16
        or len({r["layout"] for r in rows}) != 16
        or Counter(r["color"] for r in rows) != dict(orange=4, white=4, gray=4, black=4)
    ):
        raise ValueError("development panel drift")
    jobs = []
    for i, r in enumerate(rows, 1232001):
        counts = tuple(r["counts"])
        scene = sample(
            *counts, seed=f"{i}/0/0", stacks="varied" if r["varied"] else None
        )
        if (
            r["seed"] != i
            or sum(counts) != 1
            or not scene.valid()
            or layout_hash(scene) != r["layout"]
            or scene.items()[0].color != r["color"]
        ):
            raise ValueError("wrong development layout")
        jobs.append((r, scene, counts))
    return jobs


def validate(a):
    if a.shape != (8,) or not np.isfinite(a).all() or a[7] not in (-1, 1):
        raise ValueError("invalid action")


def send_observation(s, q, front, wrist):
    if q.shape != (9,) or not np.isfinite(q).all():
        raise ValueError("invalid joints")
    if any(im.shape != SHAPE or im.dtype != np.uint8 for im in (front, wrist)):
        raise ValueError("invalid RGB")
    signal(s, joints=q.tolist())
    for im in (front, wrist):
        s.sendall(im.tobytes())


def step(s, action):
    validate(action)
    signal(s, action=action.tolist())
    reply = read(s)
    if set(reply) != {"joints"}:
        raise ValueError("unexpected observation fields")
    q = np.asarray(reply["joints"], float)
    if q.shape != (9,) or not np.isfinite(q).all():
        raise ValueError("bad joints")
    images = [
        np.frombuffer(receive(s, SIZE), np.uint8).reshape(SHAPE) for _ in range(2)
    ]
    return q, *images


def episode(s, env, limit):
    import torch
    from compare3.run import score_after

    sent = 0
    signal(s, limit=limit)
    while True:
        cmd = read(s)
        if cmd == {"finish": True} and sent:
            break
        if set(cmd) != {"action"} or sent + 1 >= limit:
            raise ValueError("invalid step or frame limit")
        a = np.asarray(cmd["action"], np.float32)
        validate(a)
        obs, _, term, trunc, _ = env.step(torch.tensor(a[None], device=env.device))
        if bool((term | trunc).any()):
            raise RuntimeError("unexpected reset")
        send_observation(
            s,
            *(
                obs["policy"][k][0].cpu().numpy().copy()
                for k in ("joint_pos", "front", "wrist")
            ),
        )
        sent += 1
    score = score_after(env)
    if score["total_objects"] != 1:
        raise ValueError("wrong task")
    return dict(score=score, frames=sent)


def serve(s, out):
    import torch
    import gymnasium as gym
    from camera.adv45 import configure
    from color16.scene import ColorCfg, TASK_ID
    from color16.time_budget import configure_probe, episode_seconds, FPS
    from scale.reset import PlannedReset

    jobs = panel()
    PlannedReset.layouts = [jobs[0][1]]
    cfg = ColorCfg()
    cfg.events.reset_tableware.func = PlannedReset
    cfg.scene.num_envs = 1
    cfg.seed = SEED
    cfg.recorders = None
    cfg.use_joint_position_actions()
    cfg.num_rerenders_on_reset = 2
    cfg.outer_white_first = cfg.orange_row_outward = cfg.white_rightward = True
    configure_probe(cfg, jobs[0][2])
    env = gym.make(TASK_ID, cfg=configure(cfg, TASK_ID)).unwrapped
    try:
        if abs(env.step_dt - 1 / FPS) > 1e-6:
            raise ValueError("frame rate")
        for i, (row, scene, counts) in enumerate(jobs, 1):
            PlannedReset.layouts = [scene]
            configure_probe(env.cfg, counts)
            limit = FPS * episode_seconds(counts)
            if env.max_episode_length != limit:
                raise ValueError("episode budget")
            with torch.inference_mode():
                env.reset(seed=SEED)
                result = episode(s, env, limit)
            with (out / f"score-{i:02}.json").open("x") as f:
                json.dump(dict(result, case=row), f, indent=2, allow_nan=False)
            signal(s, finished=i)
    finally:
        env.close()


if __name__ == "__main__":
    if os.getenv("EXPCTL_STAGE") != "adv45-table":
        raise RuntimeError("simulation via expctl only")
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--fd91", type=int, required=True)
    p.add_argument("--dir91", type=Path, required=True)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    launcher = AppLauncher(args)
    try:
        with socket.socket(fileno=args.fd91) as sock:
            sock.settimeout(900)
            serve(sock, args.dir91)
    finally:
        launcher.app.close()
