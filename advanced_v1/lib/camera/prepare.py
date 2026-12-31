import os
"""CPU-only builder for the isolated camera review. No submission or model loading."""

import argparse
import hashlib
import json
import shlex
from pathlib import Path

from . import BASE, ADV45

HOME = Path(__file__).resolve().parents[1]
REPO = Path(
    os.environ.get("PHYSICALAI_REPO_ROOT", str(Path(__file__).resolve().parents[3]))
)
PYTHON = REPO / ".venv/bin/python"
WORKER = Path(os.environ.get("SAM31_PYTHON", str(PYTHON)))
SAM_PYTHON = HOME.parent / "sam31_1216/venv/bin/python"
VISION = HOME.parent / "color16_collect/vision"
THREAD = "01a28205-00dd-7c43-bbfb-e589647ba344"
SEED = 42


def verify(checkpoint, sha256):
    if checkpoint.name != "sam3.1_multiplex.pt" or not checkpoint.is_file():
        raise FileNotFoundError("expected a local SAM 3.1 multiplex checkpoint")
    if not checkpoint.stat().st_size:
        raise ValueError("empty checkpoint")
    with checkpoint.open("rb") as f:
        h = hashlib.sha256()
        for part in iter(lambda: f.read(8 << 20), b""):
            h.update(part)
    if h.hexdigest() != sha256:
        raise ValueError("checkpoint SHA-256 mismatch")


def command(*args):
    return shlex.join(list(map(str, args)))


def build(root, checkpoint, digest):
    root = root.absolute()
    checkpoint = checkpoint.absolute()
    if root.exists():
        raise FileExistsError(root)
    verify(checkpoint, digest)
    for file in (
        PYTHON,
        WORKER,
        SAM_PYTHON,
        REPO / ".venv-sim/bin/python",
        REPO / "scripts/sim_env.sh",
        HOME / "cpu.sh",
    ):
        if not file.is_file():
            raise FileNotFoundError(file)
    path = shlex.quote(f"{HOME}:{REPO}:{VISION}")
    env = f'export HF_HUB_OFFLINE=1 COLOR16_BASKETS=farther PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={path}:"${{PYTHONPATH:-}}"'
    prefix = "set -euo pipefail\n"
    verify_cmd = command(
        PYTHON,
        "-m",
        "camera.prepare",
        "--checkpoint",
        checkpoint,
        "--sha256",
        digest,
        "--verify-only",
    )
    source = [
        str(p)
        for sub in ("camera", "hybrid", "tests")
        for p in sorted((HOME / sub).glob("*.py"))
    ] + [str(HOME / "cpu.sh")]
    flag = root / "preflight.ok"
    stages = [
        dict(
            name="cpu-preflight",
            gpu=False,
            timeout_min=10,
            inputs=source + [str(checkpoint)],
            cmd=prefix
            + "\n".join(
                [
                    env,
                    "export CUDA_VISIBLE_DEVICES=''",
                    verify_cmd,
                    command(HOME / "cpu.sh", "test"),
                    command(HOME / "cpu.sh", "regression"),
                    "df -h .",
                    command("mkdir", "--", root),
                    f"printf 'ok\\n' > {shlex.quote(str(flag))}",
                ]
            ),
            done_file=str(flag),
            validate=[dict(file=str(flag), min_bytes=2)],
        )
    ]
    images = []
    for profile in (BASE, ADV45):
        out = root / profile
        meta = str(out / "camera.json")
        files = [
            str(out / f"{i}_{key}.png") for i in range(3) for key in ("front", "wrist")
        ]
        images.extend([meta, *files])
        stages.append(
            dict(
                name=profile,
                gpu=True,
                timeout_min=20,
                inputs=source + [str(flag)],
                cmd=prefix
                + "source scripts/sim_env.sh\n"
                + env
                + "\n"
                + command(
                    REPO / ".venv-sim/bin/python",
                    "-m",
                    "camera.preview",
                    "--headless",
                    "--enable_cameras",
                    "--view",
                    profile,
                    "--seed",
                    SEED,
                    "--out",
                    out,
                ),
                done_file=meta,
                validate=[
                    dict(
                        json=meta,
                        keys=["profile", "scenes", "rotation", "position", "seed"],
                    ),
                    *[dict(file=f, min_bytes=1) for f in files],
                ],
            )
        )
    summary = str(root / "diagnostic/review.json")
    stages.append(
        dict(
            name="sam31-review",
            gpu=True,
            timeout_min=15,
            inputs=source + images + [str(checkpoint), str(WORKER)],
            cmd=prefix
            + env
            + "\n"
            + verify_cmd
            + "\n"
            + command(
                PYTHON,
                "-m",
                "camera.compare",
                "--root",
                root,
                "--seed",
                SEED,
                "--python",
                WORKER,
                "--checkpoint",
                checkpoint,
            ),
            done_file=summary,
            validate=[
                dict(json=summary, keys=["scenes", "source", "training_ready"]),
                dict(file=str(root / "diagnostic/comparison.png"), min_bytes=1),
            ],
        )
    )
    return dict(
        name="adv-camera-review",
        workdir=str(REPO),
        seed=SEED,
        config=dict(checkpoint_sha256=digest, training_ready=False),
        wake=dict(thread=THREAD, on=["done", "failed"], resume=True),
        stages=stages,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--spec", type=Path)
    args = p.parse_args()
    if args.verify_only:
        verify(args.checkpoint, args.sha256)
    else:
        spec = build(args.spec.with_suffix(".outputs"), args.checkpoint, args.sha256)
        with args.spec.open("x") as out:
            json.dump(spec, out, indent=2)
