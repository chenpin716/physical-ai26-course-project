import os
import socket
from pathlib import Path
from unittest.mock import patch
import argparse
import sim91


from panel143 import panel
from sim91 import signal, read, send_observation, validate
import numpy as np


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
    from scale.plan import layout_hash
    from scale.reset import PlannedReset

    if layout_hash(env.color_layouts[0]) != layout_hash(PlannedReset.layouts[0]):
        raise ValueError("reset layout")
    score = score_after(env)
    if score["total_objects"] != sum(env.cfg.color_counts):
        raise ValueError("wrong task")
    return dict(score=score, frames=sent)


def run():
    if os.environ.get("EXPCTL_STAGE") != "adv45-table":
        raise RuntimeError("expctl only")
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    p.add_argument("--fd91", type=int, required=True)
    p.add_argument("--dir91", type=Path, required=True)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    app = AppLauncher(args)
    try:
        jobs = panel()
        with (
            socket.socket(fileno=args.fd91) as s,
            patch.multiple(sim91, panel=lambda: jobs, episode=episode),
        ):
            s.settimeout(900)
            sim91.serve(s, args.dir91)
    finally:
        app.app.close()


if __name__ == "__main__":
    run()
