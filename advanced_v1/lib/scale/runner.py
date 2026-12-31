"""One expctl GPU owner. Overlap independent CPU verification, at most two in flight."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from camera.prepare import HOME, PYTHON, REPO, WORKER
from series import STAGE, PROFILE
from .plan import BASE, PLAN


def run_queue(tasks, simulate, verify):
    pending = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for task in tasks:
            for job in pending[:]:
                if job.done():
                    job.result()
                    pending.remove(job)
            if len(pending) >= 2:
                pending.pop(0).result()
            result = simulate(task)
            pending.append(pool.submit(verify, task, result))
        for job in pending:
            job.result()


def store(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def read(p):
    return json.loads(p.read_text())


def run(root, checkpoint, tasks):
    if (
        os.getenv("EXPCTL_STAGE") != STAGE
        or os.getenv("ADV45_PROFILE") != PROFILE
        or root.resolve().parent != BASE
    ):
        raise RuntimeError("requires Adv45 collection")
    if not BASE.parent.is_mount() or not (root / "preflight.ok").is_file():
        raise RuntimeError("data disk or preflight unavailable")
    cpu = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    cpu["PYTHONPATH"] += ":" + str(HOME.parent / "v1_204_1216/skill_focus")
    cpu["HF_DATASETS_CACHE"] = str(BASE / "hf-cache")
    temp = root / "tmp"
    temp.mkdir()
    cpu["TMPDIR"] = str(temp)
    start = time.monotonic()

    def elapsed():
        return round(time.monotonic() - start, 3)

    def simulate(task):
        if (
            not BASE.parent.is_mount()
            or shutil.disk_usage(BASE).free < 20 * 2**30
            or shutil.disk_usage(HOME).free < 10 * 2**30
        ):
            raise RuntimeError("disk reserve")
        n = task["index"]
        out = root / f"episode-{n:03}"
        args = ["--seed", str(task["seed"]), "--counts", *map(str, task["counts"])]
        cmd = [
            REPO / ".venv-sim/bin/python",
            "-m",
            "live16.rollout",
            *args,
            "--out",
            out,
            "--checkpoint",
            checkpoint,
            "--worker",
            WORKER,
            "--headless",
            "--enable_cameras",
            "--sync",
            "--collect",
        ]
        if task["varied"]:
            cmd.append("--varied")
        t = elapsed()
        print("begin", n, t, flush=True)
        subprocess.run(cmd, check=True)
        if (out / "failure.log").exists():
            raise RuntimeError(
                f"simulation rejected {n}: " + (out / "failure.log").read_text()[-1200:]
            )
        r = read(out / "result.json")
        if (
            r["seed"] != task["seed"]
            or r["counts"] != task["counts"]
            or r["layout_hash"] != task["layout"]
            or r["teacher_transfers"] != sum(task["counts"])
            or r["retry_frames"]
        ):
            raise ValueError(f"simulation rejected {n}")
        return out, args, t, elapsed()

    def verify(task, result):
        out, args, t, sim = result
        subprocess.run([PYTHON, "-m", "scale.verify", out, *args], env=cpu, check=True)
        proof = read(out / "proof.json")
        receipt = dict(
            task=task, proof=proof, start=t, simulation_end=sim, verified=elapsed()
        )
        store(out / "accepted.json", receipt)
        print("accepted", out.name, receipt, flush=True)

    run_queue(tasks, simulate, verify)
    receipts = [
        read(root / f"episode-{t['index']:03}" / "accepted.json") for t in tasks
    ]
    if [r["task"] for r in receipts] != tasks:
        raise ValueError("scene inventory")
    store(root / "batch.json", dict(receipts=receipts, seconds=elapsed()))


if __name__ == "__main__":
    root, checkpoint = map(Path, sys.argv[1:3])
    indices = list(map(int, sys.argv[3:]))
    if (
        not indices
        or sorted(set(indices)) != indices
        or min(indices) < 5
        or max(indices) > 200
    ):
        raise ValueError("invalid expansion range")
    rows = read(PLAN)
    run(root, checkpoint, [rows[i - 1] for i in indices])
