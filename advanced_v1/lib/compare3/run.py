"""Cap each episode by the official budget. Only the scorer can see object state."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
from time import monotonic


def credit(attempts, score):
    # Only credit visually confirmed placements up to the final physical count.
    objects = score["per_object"].values()
    ok = Counter(x["color"] for x in objects if x["ok"])
    wrong = Counter(x["color"] for x in objects if x["in_wrong_basket"])
    for a in attempts:
        if a["command"].startswith("Pick"):
            continue
        color = a["color"]
        if a["first_success"] and ok[color]:
            ok[color] -= 1
        else:
            a["first_success"] = False
            if wrong[color]:
                a["wrong_bin"] = True
                wrong[color] -= 1


def panels(job):
    from .ranking import read
    from scale.plan import PLAN
    from scale.holdout import reserve

    hold = read(PLAN.with_name("holdout.json"))
    train = [x["task"] for x in read(job / "admission.json")["rows"]]
    if (
        hold != reserve()
        or len(train) != 200
        or len({x["seed"] for x in train + hold["skill_screen"] + hold["final"]}) != 430
    ):
        raise ValueError("changed pool or overlap")
    return hold, train


def snapshot(folder, step):
    from .ranking import read
    from hybrid.records import sha

    meta = read(folder / "checkpoint.json")
    if (
        meta["step"] != step
        or meta["adapter_sha"] != sha(folder / "adapter.safetensors")
        or meta["recipe_sha"] != sha(folder / "recipe.json")
    ):
        raise ValueError("model hash or step mismatch")
    return meta["adapter_sha"]


def score_after(env):
    from scripts.evaluate_color16 import score_final_state, _read_post_episode_gt

    active = sorted(env.color_layouts[0].poses().keys())
    score = score_final_state(active, *_read_post_episode_gt(env, active))
    return json.loads(json.dumps(score, default=lambda v: v.item(), allow_nan=False))


def evaluate(args, stack):
    import gymnasium as gym
    import torch
    from camera.adv45 import configure
    from camera.prepare import WORKER, PYTHON
    from color16.scene import ColorCfg, TASK_ID
    from color16.layout import sample, BASKET_PROFILE
    from color16.time_budget import configure_probe, episode_seconds, FPS
    from scale.reset import PlannedReset
    from foodcourt_v2.sam31_worker import Sam31Process
    from .bridge import Client
    from .ranking import read, save, NAMES, select, exam
    from .rollout import run

    if BASKET_PROFILE != "farther" or not (args.base / "verified.ok").is_file():
        raise ValueError("configuration mismatch")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    hold, train = panels(args.job)
    if args.smoke:
        folder = args.job.parent / "adv45-pi05-c1-r1/checkpoints"
        names = {"final": 150}
    else:
        folder = args.job / "checkpoints"
        names = NAMES
    digests = {name: snapshot(folder / name, n) for name, n in names.items()}
    if len(set(digests.values())) != len(names):
        raise ValueError("duplicate checkpoint")
    worker = stack.enter_context(closing(Sam31Process(WORKER, args.checkpoint)))
    client = stack.enter_context(
        closing(Client(PYTHON, args.job / "payload", args.base, folder))
    )

    def layout(case):
        return sample(
            *case["counts"],
            seed=f"{case['seed']}/0/0",
            stacks="varied" if case["varied"] else None,
        )

    first = train[0] if args.smoke else hold["skill_screen"][0]
    PlannedReset.layouts = [layout(first)]
    cfg = ColorCfg()
    cfg.events.reset_tableware.func = PlannedReset
    cfg.scene.num_envs = 1
    cfg.seed = first["seed"]
    cfg.recorders = None
    cfg.use_joint_position_actions()
    cfg.num_rerenders_on_reset = 2
    cfg.outer_white_first = cfg.orange_row_outward = cfg.white_rightward = True
    configure_probe(cfg, (4, 4, 4, 4))
    env = gym.make(TASK_ID, cfg=configure(cfg, TASK_ID)).unwrapped
    stack.callback(env.close)
    if abs(env.step_dt - 1 / FPS) > 1e-6:
        raise ValueError("frame rate")

    def step(action):
        obs, _, term, trunc, _ = env.step(torch.tensor(action[None], device=env.device))
        if bool((term | trunc).any()):
            raise RuntimeError("unexpected reset")
        return tuple(
            obs["policy"][k][0].cpu().numpy().copy()
            for k in ("joint_pos", "front", "wrist")
        )

    def trial(part, name, case):
        seed = case["seed"]
        file = out / part / name / f"{seed}.json"
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists():
            return read(file)
        start = monotonic()
        client.start(name, seed, digests[name])
        PlannedReset.layouts = [layout(case)]
        configure_probe(env.cfg, tuple(case["counts"]))
        limit = FPS * episode_seconds(case["counts"])
        if env.max_episode_length < limit:
            raise RuntimeError("short environment horizon")
        with torch.inference_mode():
            env.reset(seed=seed)
            result = run(step, worker, client, limit)
            score = score_after(env)
        credit(result["attempts"], score)
        result.update(
            case=case,
            seed=seed,
            model=name,
            sha=digests[name],
            system="hybrid",
            seconds=monotonic() - start,
            free_mib_after_trial=torch.cuda.mem_get_info()[0] // 2**20,
            score=score,
            official_full_success=score["full_success"],
        )
        if result["frames"] > limit or score["total_objects"] != sum(case["counts"]):
            raise ValueError("invalid rollout")
        save(
            file,
            json.loads(json.dumps(result, default=lambda v: v.item(), allow_nan=False)),
        )
        print(
            part,
            name,
            seed,
            result["frames"],
            score["completed_objects"],
            result["reason"],
            round(result["seconds"], 1),
            flush=True,
        )
        return result

    if args.smoke:
        row = trial("integration", "final", first)
        calls = sum(x["queries"] for x in row["transfers"])
        if not calls or not row["sam_calls"]:
            raise RuntimeError("integration never reached model " + row["reason"])
        return dict(
            calibration_only=True,
            free_mib_after_trial=row["free_mib_after_trial"],
            queries=calls,
            sam_calls=row["sam_calls"],
            stop=row["reason"],
        )
    pool = hold["skill_screen"]
    results = {n: [] for n in names}
    for i, case in enumerate(pool):
        keys = list(names)
        k = i % len(keys)
        for name in keys[k:] + keys[:k]:
            results[name].append(trial("screen", name, case))
    if not all(
        any(t["queries"] for r in trials for t in r["transfers"])
        for trials in results.values()
    ):
        raise RuntimeError("missing policy evidence in screen")
    selection = select(pool, results, digests)
    decision = out / "selection.json"
    if decision.exists():
        if read(decision) != selection:
            raise ValueError("ranking changed")
    else:
        save(decision, selection)
    report = dict(
        selection=selection, checkpoint=str(folder / selection["winner"]), final=None
    )
    if selection["advance"]:
        final = [trial("final", selection["winner"], x) for x in hold["final"]]
        report["final"] = exam(hold, selection, final, [x["seed"] for x in train])
    return report


def main():
    if os.getenv("EXPCTL_STAGE") != "adv45-table":
        raise RuntimeError("requires expctl")
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    for key in ("job", "out", "base", "checkpoint"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    launch = AppLauncher(args)
    try:
        from .ranking import save

        with ExitStack() as stack:
            report = evaluate(args, stack)
        save(args.out / "summary.json", report)
    finally:
        launch.app.close()


if __name__ == "__main__":
    main()
