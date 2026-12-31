"""First-EMA integration test on frozen training observations. Never an estimate of task success."""

import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from safetensors import safe_open
from check91 import BASE
from fetch91 import OUT, STEP, JOB, RUN, read, need, receipt, verify, sha
from policy90 import Actor, runtime, PAYLOAD
from data46 import model_input
from stream62 import decode
from timing64 import inverse
from projection90 import project
from hybrid.vision import Reobserve

EPISODES = (58, 82, 70, 1)
RESULT = OUT / "probe-r1"


def snapshot():
    rec = read(OUT / "receipt.json")
    need(
        rec["job_id"] == JOB
        and rec["training_run"] == RUN
        and rec["step"] == STEP
        and rec["inputs_sha"] == receipt(),
        "wrong run",
    )
    folder = OUT / f"step{STEP}"
    verify(folder, rec["sha256"])
    return folder


def samples():
    spec = runtime()
    root = PAYLOAD.parent
    need(sha(root / "verification.json") == spec["verification_sha"], "source index")
    manifest = read(root / "verification.json")
    hashes = {
        name: dig
        for dig, name in (
            s.split("  ", 1)
            for s in (PAYLOAD / "inputs.sha256").read_text().splitlines()
        )
    }
    for name in ("commands.json", "windows.safetensors"):
        need(sha(PAYLOAD / name) == hashes[name], name)
    commands = read(PAYLOAD / "commands.json")
    with safe_open(PAYLOAD / "windows.safetensors", framework="np") as f:
        for number in EPISODES:
            row = manifest[number - 1]
            src = row["source"]
            n = src["frames"]
            start = sum(spec["lengths"][: number - 1])
            need(
                n == spec["lengths"][number - 1] and src["task"]["index"] == number,
                "mismatched index",
            )
            q = f.get_slice("state")[start : start + n].astype(float)
            z = f.get_slice("action")[start : start + n, :1, :].reshape(n, 8)
            need(np.isfinite(q).all() and np.isfinite(z).all(), "nonfinite trajectory")
            folder = Path(src["path"])
            need(
                sha(folder / "collection.json") == src["collection_sha"],
                "changed capture",
            )
            need(
                sha(folder / "result.json")
                == read(folder / "collection.json")["files"]["result.json"],
                "changed phases",
            )
            phases = read(folder / "result.json")["phases"]
            label = np.repeat(
                [r["phase"] for r in phases],
                np.diff([r["frame"] for r in phases] + [n]),
            )
            selected = {0, n - 1}
            for r in phases:
                selected.add(r["frame"])
                if r["phase"] in (2, 6):
                    selected.update(r["frame"] + delta for delta in (-2, -1, 1, 2))
            part = root / "rgb" / f"{number:03}"
            for name in ("front.mp4", "wrist.mp4"):
                need(sha(part / name) == row["files"]["native/" + name], "RGB digest")
            for t, (front, wrist) in enumerate(
                zip(
                    decode(part / "front.mp4", n),
                    decode(part / "wrist.mp4", n),
                    strict=True,
                )
            ):
                if t in selected:
                    command = commands[start + t]
                    live = model_input(
                        torch.from_numpy(front[None]),
                        torch.from_numpy(wrist[None]),
                        torch.from_numpy(q[t : t + 1]),
                        [command],
                    )
                    yield (
                        dict(
                            episode=number, tick=t, command=command, phase=int(label[t])
                        ),
                        live,
                        q[t],
                        q[t, :7] - q[max(t - 1, 0), :7],
                        z[t],
                    )


def sample_metric(meta, q, v, target, z):
    x = q[None, :7]
    pred = z[None]
    _, ok = inverse(x, pred)
    _, timed = project(x, v[None], pred, np.array([meta["phase"] in (0, 4, 7)]))
    return dict(
        **meta,
        mm=float(np.linalg.norm(target[:3] - z[:3]) * 1000),
        rotation_vector_difference_mrad=float(
            np.linalg.norm(target[3:6] - z[3:6]) * 1000
        ),
        expected_gripper=int(target[7]),
        expected_event=int(target[6]),
        grip=bool(target[7] == z[7]),
        event=bool(target[6] == z[6]),
        ik=bool(ok[0]),
        timed=bool(timed[0]),
        z=z.tolist(),
    )


def summarize(rows):
    good = [r for r in rows if "z" in r]
    return dict(
        total=len(rows),
        decoded=len(good),
        grip_correct=sum(r["grip"] for r in good),
        event_correct=sum(r["event"] for r in good),
        ik=sum(r["ik"] for r in good),
        timed=sum(r["timed"] for r in good),
        tcp_mm_p50_p95=np.percentile([r["mm"] for r in good], [50, 95]).tolist()
        if good
        else None,
    )


def main():
    need(
        os.getenv("EXPCTL_STAGE") == "adv45-table" and torch.cuda.is_available(),
        "expctl GPU only",
    )
    folder = snapshot()
    RESULT.mkdir()
    start = time.monotonic()
    actor = Actor.from_checkpoint(BASE, folder)
    rows = []
    for meta, live, q, v, target in samples():
        if meta["tick"] == 0:
            torch.manual_seed(2260001)
            actor.command = None
        try:
            z = actor._infer(live)
            r = sample_metric(meta, q, v, target, z)
        except Reobserve as exc:
            r = dict(**meta, stop=str(exc))
        rows.append(r)
    report = dict(
        step=STEP,
        job_id=JOB,
        closed_loop=False,
        training_layouts=True,
        diagnostic_only=True,
        digest=sha(folder / "adapter.safetensors"),
        all=summarize(rows),
        by_command={
            s: summarize([r for r in rows if r["command"] == s])
            for s in sorted(set(r["command"] for r in rows))
        },
        elapsed_s=time.monotonic() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    (RESULT / "rows.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    print(json.dumps(report), flush=True)
    need(
        report["all"]["decoded"] > 0 and len(report["by_command"]) == 5,
        "no valid prediction or missing command",
    )
    (RESULT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
