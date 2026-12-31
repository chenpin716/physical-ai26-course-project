"""Persistent single-GPU IsaacSim worker for Color16 streaming collection.

Boots IsaacLab once in `.venv-sim`, then accepts JSON commands on stdin:
  - {"cmd": "prepare", "counts": ..., "seed": ..., "columns": ..., "travel_weight": 0.22, "output": ...}
      Resets env, sets up expert, saves 0000_front.png + target_0 metadata (~0.15s) for step=0 RGB fast-fail.
  - {"cmd": "run_prepared"}
      Continues stepping the already-reset episode to completion (zero double-reset!).
  - {"cmd": "run", ...}
      Single-shot reset + full simulation (backward compatible).
  - QUIT
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

RESULT_TAG = "__COLOR16_WORKER_RESULT__:"


def _make_expert(load_expert):
    expert = load_expert()()
    expert.cup_reach = True
    expert.avoid_neighbor = True
    expert.floor_guard = True
    expert.rim_pick = True
    expert.diagonal_pick = True
    expert.settle_pick = True
    expert.orange_hover = True
    expert.bowl_damping = True
    expert.bowl_guard = True
    expert.high_carry = True
    expert.crossing_guard = True
    expert.short_arc = True
    expert.wrist_guard = True
    expert.approach_guard = True
    expert.hover_brake = True
    expert.cup_brake = True
    expert.high_retreat = False
    expert.fourth_only = True
    expert.align_bases = True
    expert.center_bases = True
    return expert


def _reset_round_counter(env):
    em = getattr(env, "event_manager", None)
    if em is None:
        return
    for terms in getattr(em, "_mode_term_cfgs", {}).values():
        for cfg in terms:
            fn = getattr(cfg, "func", None)
            if hasattr(fn, "rounds"):
                fn.rounds = [0] * env.num_envs


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("--screen-transfers", action="store_true")
    parser.add_argument("--ready-tag", default="__COLOR16_WORKER_READY__")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.enable_cameras:
        parser.error("must pass --enable_cameras")

    launcher = AppLauncher(args)
    try:
        import gymnasium as gym
        import torch
        from PIL import Image
        from color16.expert import load_expert
        from color16.motion_probe import BASKET_PROFILE, probe
        from color16.scene import TASK_ID, ColorCfg
        from color16.time_budget import configure_probe

        if BASKET_PROFILE != "farther":
            raise RuntimeError(f"Expected COLOR16_BASKETS=farther, got {BASKET_PROFILE!r}")

        detector = None
        if args.screen_transfers:
            from color16.closed_loop import make_robust_detector
            detector = make_robust_detector()
        cfg = ColorCfg()
        cfg.scene.num_envs = 1
        cfg.seed = 42
        cfg.recorders = None
        cfg.use_joint_position_actions()
        cfg.num_rerenders_on_reset = 2
        cfg.outer_white_first = True
        cfg.space_white_pair = False
        cfg.white_rightward = True
        cfg.full_row_outward = False
        cfg.orange_row_outward = True
        cfg.travel_weight = 0.22
        configure_probe(cfg, (4, 4, 4, 4))

        env = gym.make(TASK_ID, cfg=cfg).unwrapped
        try:
            print("\n" + args.ready_tag, flush=True)
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                if line == "QUIT":
                    break
                req = json.loads(line)
                cmd = req.get("cmd", "run")
                out_dir = Path(req["output"])
                counts = [int(x) for x in req["counts"]]
                seed = int(req["seed"])
                columns = req["columns"]
                travel_weight = float(req.get("travel_weight", 0.22))
                resp = {"ok": False, "output": str(out_dir), "error": None}
                try:
                    env.cfg.seed = seed
                    env.cfg.source_stacks = {"columns": columns}
                    env.cfg.travel_weight = travel_weight
                    configure_probe(env.cfg, counts)
                    _reset_round_counter(env)
                    if cmd == "precheck":
                        # Fast 0.15s reset + step-0 front RGB capture for instant RGB fast-fail.
                        out_dir.mkdir(parents=True, exist_ok=True)
                        with torch.inference_mode():
                            obs, _ = env.reset()
                            expert = _make_expert(load_expert)
                            expert.setup(env)
                            expert.reset()
                            cue0 = expert.plans[0][0].cue(0)
                            img = obs["policy"]["front"][0].cpu().numpy().astype("uint8")
                            pre_png = out_dir / "precheck_front.png"
                            Image.fromarray(img).save(pre_png)
                        resp["ok"] = True
                        resp["precheck_png"] = str(pre_png)
                        resp["target"] = cue0.target
                        resp["text"] = cue0.text
                    else:
                        out_dir.mkdir(parents=True, exist_ok=False)
                        probe_args = SimpleNamespace(
                            counts=counts,
                            seed=seed,
                            output=out_dir,
                            capture_raw=True,
                            trace_release=True,
                            reject_poor_pick=True,
                            transfer_detector=detector,
                            travel_weight=travel_weight,
                        )
                        with torch.inference_mode():
                            expert = _make_expert(load_expert)
                            probe(env, probe_args, expert)
                        resp["ok"] = True
                except Exception as exc:
                    resp["error"] = f"{type(exc).__name__}: {exc}"
                    resp["traceback"] = traceback.format_exc(limit=4)
                print("\n" + RESULT_TAG + json.dumps(resp), flush=True)
        finally:
            env.close()
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
