"""Unique expctl spec for the integrated Adv45 rehearsal."""

import argparse
import json
import os
from pathlib import Path
from teacher.prepare import rehearsal
from . import STAGE, PROFILE
from camera.prepare import HOME, REPO, WORKER, PYTHON, command, THREAD


FOCUS = HOME.parent / "v1_204_1216/skill_focus"


def supervision_command(*args):
    # Run the same isolated CPU imports in preflight and after simulation.
    path = ":".join(
        map(str, (HOME, REPO, FOCUS, HOME.parent / "color16_collect/vision"))
    )
    return command("env", "CUDA_VISIBLE_DEVICES=", f"PYTHONPATH={path}", PYTHON, *args)


def prepare(revision):
    if revision < 1 or os.environ.get("CODEX_THREAD_ID", THREAD) != THREAD:
        raise ValueError("wrong revision or thread")
    base = json.loads((HOME / "review/adv45-teacher16-r1.json").read_text())
    ck = next(
        Path(p)
        for p in base["stages"][0]["inputs"]
        if p.endswith("/sam3.1_multiplex.pt")
    )
    name = f"adv45-live16-r{revision}"
    file = HOME / "review" / (name + ".json")
    root = file.with_suffix(".outputs")
    out = root / "rollout"
    job = rehearsal(
        root, ck, base["config"]["checkpoint_sha256"], base["seed"], revision
    )
    cpu, sim, _ = job["stages"]
    job.update(name=name, stages=[cpu, sim])
    job["config"].update(
        scope="Collection rehearsal only. RGB-only SAM, DP and live joint feedback. No policy evaluation.",
        planner="mask-rim-access-dp-feedback-arrival-wrist-handoff",
        revision=revision,
    )
    cpu["inputs"].extend(str(p) for p in sorted((HOME / "live16").glob("*.py")))
    cpu["inputs"] += list(
        map(
            str,
            [
                FOCUS / "focus.py",
                FOCUS / "foreground.py",
                REPO / "foodcourt_v2/sam31_worker.py",
                REPO / "scripts/sadp/dp_planner.py",
                HOME / "review/adv45-teacher16-r1.outputs/masks/samples.json",
                HOME / "review/adv45-teacher16-r1.outputs/masks/00000.npz",
            ],
        )
    )
    cpu["cmd"] += "\n" + command(
        REPO / ".venv-sim/bin/python",
        "-c",
        "import live16.expert, live16.rollout, foodcourt_v2.sam31_worker",
    )
    cpu["cmd"] += "\n" + supervision_command("-c", "import live16.supervision")
    sim["name"] = STAGE
    sim["inputs"] = cpu["inputs"] + [cpu["done_file"]]
    prefix = sim["cmd"].rsplit("\n", 1)[0]
    sim["cmd"] = (
        prefix
        + f"\nexport ADV45_PROFILE={PROFILE}\n"
        + command(
            REPO / ".venv-sim/bin/python",
            "-m",
            "live16.rollout",
            "--seed",
            base["seed"],
            "--out",
            out,
            "--worker",
            WORKER,
            "--checkpoint",
            ck,
            "--headless",
            "--enable_cameras",
        )
        + "\n"
        + command(PYTHON, "-m", "live16.accept", out)
        + "\n"
        + supervision_command("-m", "live16.supervision", out)
        + " > "
        + command(out / "supervision.json")
    )
    sim["validate"].append(
        dict(
            json=str(out / "feedback.json"),
            keys=["guard_ms", "decisions", "corrections"],
        )
    )
    sim["validate"].append(
        dict(
            json=str(out / "supervision.json"),
            keys=["policy_queries", "contacts", "items"],
        )
    )
    with file.open("x") as stream:
        json.dump(job, stream, indent=2)
    print(file)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--revision", type=int, required=True)
    prepare(p.parse_args().revision)
