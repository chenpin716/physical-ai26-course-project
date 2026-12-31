"""Build a new, isolated teacher-only simulation and image-only SAM stage."""

import argparse
import json
from pathlib import Path
from camera.prepare import HOME, REPO, PYTHON, WORKER, build, command
from .rollout import MOTION, SLOTS


def rehearsal(root, checkpoint, digest, seed, revision):
    root = root.absolute()
    job = build(root, checkpoint, digest)
    cpu, _, sim, shadow = job["stages"]
    python = REPO / ".venv-sim/bin/python"
    sources = sorted((HOME / "teacher").glob("*.py"))
    sources += [
        REPO / "color16" / (k + ".py")
        for k in (
            "scene",
            "expert",
            "time_budget",
            "demonstration",
            "controller",
            "layout",
            "base_alignment",
            "cup_reach",
            "cup_brake",
            "retreat_height",
        )
    ]
    sources.append(
        REPO
        / "packages/simulator/src/simulator/datagen/state_machine/tableware_sorting_multi.py"
    )
    cpu["inputs"].extend(map(str, sources + [WORKER]))
    cpu["cmd"] += (
        "\n"
        + command(
            python,
            "-c",
            "import teacher.rollout, color16.expert, color16.demonstration, camera.rgb_samples",
        )
        + "\n/usr/bin/ffmpeg -version"
    )
    out = root / "rollout"
    clean = out / "clean"
    stage = dict(
        name="adv45-collection-rehearsal",
        gpu=True,
        timeout_min=25,
        inputs=cpu["inputs"] + [cpu["done_file"]],
        cmd=sim["cmd"].rsplit("\n", 1)[0]
        + "\n"
        + command(
            python,
            "-m",
            "teacher.rollout",
            "--seed",
            seed,
            "--out",
            out,
            "--headless",
            "--enable_cameras",
        ),
        done_file=str(out / "result.json"),
        validate=[
            dict(
                json=str(out / "result.json"),
                keys=[
                    "steps",
                    "teacher_transfers",
                    "training_ready",
                    "status",
                    "phases",
                ],
            ),
            *(
                dict(file=str(out / name), min_bytes=1000)
                for name in (
                    "front.mp4",
                    "wrist.mp4",
                    "actions.npz",
                    "clean/end_front.png",
                    "clean/end_wrist.png",
                )
            ),
        ],
    )
    masks = root / "masks"
    shadow.update(
        name="sam31-shadow",
        inputs=[
            str(clean / "00000.png"),
            str(clean / "end_front.png"),
            str(checkpoint),
            str(WORKER),
            str(HOME / "camera/rgb_samples.py"),
        ],
        cmd=shadow["cmd"].rsplit("\n", 1)[0]
        + "\n"
        + command(
            PYTHON,
            "-m",
            "camera.rgb_samples",
            "--clean",
            clean,
            "--out",
            masks,
            "--python",
            WORKER,
            "--checkpoint",
            checkpoint,
        ),
        done_file=str(masks / "samples.json"),
        validate=[
            dict(
                json=str(masks / "samples.json"),
                keys=["samples", "source", "training_ready"],
            )
        ],
    )
    job.update(
        name=f"adv45-teacher16-r{revision}", seed=seed, stages=[cpu, stage, shadow]
    )
    job["config"].update(
        scope="Single collection rehearsal. Truth inside teacher only. No evaluation or training.",
        motion=MOTION,
        slot_options=SLOTS,
        revision=revision,
    )
    return job


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--revision", type=int, required=True)
    args = p.parse_args()
    base = json.loads(args.base.read_text())
    ck = next(
        Path(s)
        for s in base["stages"][0]["inputs"]
        if s.endswith("/sam3.1_multiplex.pt")
    )
    file = HOME / f"review/adv45-teacher16-r{args.revision}.json"
    job = rehearsal(
        file.with_suffix(".outputs"),
        ck,
        base["config"]["checkpoint_sha256"],
        args.seed,
        args.revision,
    )
    with file.open("x") as f:
        json.dump(job, f, indent=2)
