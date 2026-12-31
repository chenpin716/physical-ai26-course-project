"""Isolated, event-driven proof or one previously authorized batch."""

import argparse
import json
import os
from pathlib import Path
from camera.prepare import HOME, REPO, WORKER, THREAD, command
from live16.prepare import FOCUS, supervision_command
from live16 import STAGE, PROFILE
from teacher.prepare import rehearsal

PROOF = ((121707, (4, 4, 4, 4)),)
# black, gray, orange, white. Same tasks in two disjoint layout sets.
TASKS = (
    (2, 0, 1, 1),
    (0, 2, 1, 1),
    (1, 1, 2, 0),
    (1, 1, 0, 2),
    (2, 1, 1, 2),
    (1, 2, 2, 1),
    (2, 2, 2, 2),
    (3, 1, 2, 2),
)
SETS = {
    "proof": PROOF,
    **{
        group: tuple((base + j, counts) for j, counts in enumerate(TASKS))
        for group, base in (("a", 1217201), ("b", 1217301))
    },
}


def prepare(group, revision, start=1, *, collection=None):
    collect = collection is not None
    if collect:
        from series import PROFILE as profile, STAGE as stage

        pool = collection
    else:
        profile, stage, pool = PROFILE, STAGE, SETS[group]
    if revision < 1 or os.environ.get("CODEX_THREAD_ID", THREAD) != THREAD:
        raise ValueError("wrong revision or thread")
    if not 1 <= start <= len(pool):
        raise ValueError("invalid start index")
    tasks = pool[start - 1 :]
    base = json.loads((HOME / "review/adv45-live16-r7.json").read_text())
    checkpoint = next(
        Path(p)
        for p in base["stages"][0]["inputs"]
        if p.endswith("/sam3.1_multiplex.pt")
    )
    kind = "collect" if collect else "sync"
    name = f"adv45-{kind}-{group}-r{revision}"
    file = HOME / "review" / (name + ".json")
    root = file.with_suffix(".outputs")
    job = rehearsal(
        root, checkpoint, base["config"]["checkpoint_sha256"], tasks[0][0], revision
    )
    cpu, sim, _ = job["stages"]
    job.update(
        name=name,
        stages=[cpu, sim],
        seed=tasks[0][0],
        wake=dict(thread=THREAD, on=["done", "failed"], resume=True),
    )
    job["config"].update(
        scope=(
            "V1 Adv45 teacher demonstrations. No policy training or evaluation."
            if collect
            else "Synchronized collection rehearsal only. No policy training or evaluation."
        ),
        group=group,
        first_episode=start,
        tasks=tasks,
        baseline="live16-r7",
        training_ready=False,
    )
    files = [
        p
        for sub in ("pilot", "live16", "series")
        for p in sorted((HOME / sub).glob("*.py"))
    ]
    files.extend(
        [
            FOCUS / "focus.py",
            FOCUS / "foreground.py",
            REPO / "foodcourt_v2/sam31_worker.py",
            REPO / "scripts/sadp/dp_planner.py",
            HOME / "review/adv45-teacher16-r1.outputs/masks/samples.json",
            HOME / "review/adv45-teacher16-r1.outputs/masks/00000.npz",
        ]
    )
    cpu["inputs"] += list(map(str, files))
    python = REPO / ".venv-sim/bin/python"
    pre = cpu["cmd"].splitlines()
    flag = next(line for line in pre if line.startswith("printf "))
    pre.remove(flag)
    if collect:
        pre.extend(
            [
                command(python, "-c", "import series.physics"),
                supervision_command("-c", "import series.bundle, series.markers"),
            ]
        )
    pre.extend(
        [
            command(
                python,
                "-c",
                "import live16.expert, live16.rollout, pilot.capture, foodcourt_v2.sam31_worker",
            ),
            supervision_command("-c", "import pilot.verify, live16.supervision"),
            flag,
        ]
    )
    cpu["cmd"] = "\n".join(pre)
    sim.update(
        name=stage,
        inputs=cpu["inputs"] + [cpu["done_file"]],
        timeout_min=25 * len(tasks),
    )
    prefix = sim["cmd"].rsplit("\n", 1)[0]
    commands = [prefix, f"export ADV45_PROFILE={profile}"]
    if collect:
        commands.extend(
            [
                "export HF_DATASETS_CACHE="
                + command(HOME / ".pytest_cache/hf-datasets"),
                "export OMP_NUM_THREADS=1",
            ]
        )
    reserve = 10 if collect else 6
    checks = []
    for k, (seed, counts) in enumerate(tasks, start - 1):
        out = root / ("rollout" if group == "proof" else f"episode-{k + 1:02}")
        opts = ("--seed", seed, "--counts", *counts)
        commands.extend(
            [
                supervision_command(
                    "-c",
                    f"import shutil,sys;sys.exit(0 if shutil.disk_usage('.').free>{reserve}*2**30 else 'insufficient free space')",
                ),
                command(
                    python,
                    "-m",
                    "live16.rollout",
                    *opts,
                    "--out",
                    out,
                    "--worker",
                    WORKER,
                    "--checkpoint",
                    checkpoint,
                    "--headless",
                    "--enable_cameras",
                    "--sync",
                    *(("--collect",) if collect else ()),
                ),
                supervision_command(
                    "-m", "series.bundle" if collect else "pilot.verify", out, *opts
                ),
            ]
        )
        if collect:
            checks.extend(
                [
                    dict(
                        json=str(out / "collection.json"),
                        keys=["rows", "video_frames", "readback", "files"],
                    ),
                    dict(
                        json=str(out / "fsm_quality.json"),
                        keys=["items", "cup_drift_mm"],
                    ),
                    dict(
                        json=str(out / "lerobot/meta/info.json"),
                        keys=["features", "total_frames"],
                    ),
                ]
            )
        checks.extend(
            [
                dict(
                    json=str(out / "sync.json"),
                    keys=["frames", "bindings", "reader_equal", "passed"],
                ),
                dict(
                    json=str(out / "supervision.json"),
                    keys=["policy_queries", "contacts", "items"],
                ),
                dict(
                    json=str(out / "native/verified.json"),
                    keys=["frames", "raw_sha", "files"],
                ),
                *(
                    dict(file=str(out / n), min_bytes=1000)
                    for n in (
                        "native/front.mp4",
                        "native/wrist.mp4",
                        "native/guides.parquet",
                        "native/frames.parquet",
                        "last.png",
                        "review-0.jpg",
                    )
                ),
            ]
        )
    flag = root / "verified.ok"
    commands.append("printf 'ok\\n' > " + command(flag))
    sim.update(
        cmd="\n".join(commands),
        done_file=str(flag),
        validate=checks + [dict(file=str(flag), min_bytes=2)],
    )
    with file.open("x") as f:
        json.dump(job, f, indent=2)
    print(file)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=SETS)
    p.add_argument("revision", type=int)
    p.add_argument("--start", type=int, default=1)
    args = p.parse_args()
    prepare(args.group, args.revision, args.start)
