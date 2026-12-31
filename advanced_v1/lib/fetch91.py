"""Event-driven transfer from the registered Nano5 job. No Slurm changes."""

from pathlib import Path
import ctypes
import hashlib
import json
import os
import re
import select
import shlex
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
SSD = Path("/mnt/nvme2/work/physical-ai-v2")
OUT = SSD / "runs/v1-535869-step20000"
STEPS = HERE.parent / "steps87"
RUN = "adv45-v1-tcp-r2-6bfb03de90"
JOB = "535869"
STEP = 20000
ROOT = Path("/mnt/data2tb/adv45-v1-steps87/adv45-v1-tcp-r2")
STATE = Path.home() / ".local/state/expctl" / RUN
PARENT = Path("/mnt/data2tb/adv45-v1-tcp-r2/payload")
SSH = [
    "ssh",
    "-S",
    "/tmp/nano5_mux.sock",
    "-o",
    "BatchMode=yes",
    "-o",
    "ProxyCommand=false",
    "-o",
    "ConnectTimeout=10",
]
HOST = "allen0416@nano5.nchc.org.tw"
REMOTE = "physicalai26/dispatch/adv45-v1-tcp-r2"
FILES = (
    "adapter.safetensors",
    "checkpoint.json",
    "recipe.json",
    "joint_bins.npy",
    "stats.safetensors",
)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def need(ok, message):
    if not ok:
        raise ValueError(message)


def receipt():
    r = read(ROOT / "submitted83.json")
    h = read(ROOT / "handoff.json")
    need(
        r == dict(training_run=RUN, job_id=JOB) and h["training_run"] == RUN,
        "training receipt mismatch",
    )
    need(
        sha(ROOT / "payload/inputs.sha256") == h["inputs_sha"]
        and sha(PARENT / "inputs.sha256") == h["parent_sha"],
        "manifest changed",
    )
    for name in (
        "dataset.json",
        "data46.py",
        "model46.py",
        "learning46.py",
        "focus.py",
        "foreground.py",
    ):
        need(sha(PARENT / name) == sha(ROOT / "payload" / name), "deployment mismatch")
    return h["inputs_sha"]


def verify(p, hashes):
    from policy90 import check_checkpoint, model46
    from safetensors.torch import load_file
    from data46 import restore_processors

    need(set(hashes) == set(FILES) == {f.name for f in p.iterdir()}, "wrong file set")
    for name in FILES:
        f = p / name
        need(
            f.is_file() and not f.is_symlink() and sha(f) == hashes[name],
            "digest mismatch " + name,
        )
    check_checkpoint(p)
    info = read(p / "checkpoint.json")
    desc = read(p / "recipe.json")
    need(
        info["step"] == info["metrics"]["ema_updates"] == STEP
        and desc["steps_per_epoch"] == 12952,
        "wrong EMA step",
    )
    need(
        info["base"] == model46.UPSTREAM and info["rank"] == model46.RANK, "wrong base"
    )
    for obj, key, file in [
        (info, "adapter_sha", FILES[0]),
        (info, "recipe_sha", FILES[2]),
        (desc, "bins_sha", FILES[3]),
        (desc, "norm_sha", FILES[4]),
    ]:
        need(obj[key] == hashes[file], "wrong internal hash " + file)
    model46.check_adapter(load_file(p / FILES[0], device="cpu"))
    restore_processors(p)


def remote_hashes(digest):
    cmd = f"""set -eu
cd {REMOTE}
test -f train-{JOB}.log
echo '{digest}  inputs.sha256' | sha256sum --quiet -c -
test -s checkpoints/step{STEP}/checkpoint.json || exit 42
cd checkpoints/step{STEP}
sha256sum {" ".join(FILES)}"""
    result = subprocess.run(
        [*SSH, HOST, cmd], capture_output=True, text=True, timeout=120
    )
    if result.returncode == 42:
        return None
    if result.returncode:
        raise RuntimeError(
            f"Nano5 read failed ({result.returncode}): {result.stderr[-240:]}"
        )
    hashes = {}
    for line in result.stdout.splitlines():
        h, k = line.split("  ", 1)
        need(
            re.fullmatch("[a-f0-9]{64}", h) and k in FILES and k not in hashes,
            "remote inventory",
        )
        hashes[k] = h
    need(len(hashes) == len(FILES), "incomplete inventory")
    return hashes


def retrieve(digest):
    hashes = remote_hashes(digest)
    if hashes is None:
        return False
    with tempfile.TemporaryDirectory(dir=OUT, prefix="incoming-") as tmp:
        p = Path(tmp)
        subprocess.run(
            [
                "rsync",
                "-rt",
                "--files-from=-",
                "-e",
                shlex.join(SSH),
                f"{HOST}:{REMOTE}/checkpoints/step{STEP}/",
                str(p) + "/",
            ],
            input="\n".join(FILES) + "\n",
            text=True,
            timeout=600,
            check=True,
        )
        need(remote_hashes(digest) == hashes, "files changed during transfer")
        verify(p, hashes)
        dest = OUT / f"step{STEP}"
        need(not dest.exists(), "snapshot already published")
        p.rename(dest)
    saved = dict(
        job_id=JOB, training_run=RUN, step=STEP, sha256=hashes, inputs_sha=digest
    )
    tmp = OUT / "receipt.part"
    tmp.write_text(json.dumps(saved, indent=2) + "\n")
    tmp.rename(OUT / "receipt.json")
    print("Validated and published", dest, flush=True)
    return True


def wait_for_snapshot():
    need(
        os.getenv("EXPCTL_STAGE") == "snapshot"
        and os.getenv("CUDA_VISIBLE_DEVICES") == "",
        "CPU expctl only",
    )
    digest = receipt()
    OUT.mkdir(mode=0o700, exist_ok=False)
    folder = STEPS / "observations"
    lib = ctypes.CDLL(None, use_errno=True)
    fd = lib.inotify_init1(os.O_CLOEXEC)
    need(fd >= 0, "inotify")
    for directory in (folder, STATE):
        need(lib.inotify_add_watch(fd, os.fsencode(directory), 0x80) >= 0, "watch")
    due = 0
    while True:
        state = read(STATE / "state.json")
        stage = state["stages"]["two-h100"]
        need(
            state["run_id"] == RUN and str(stage["job_id"]) == JOB,
            "wrong registered training",
        )
        terminal = stage["status"] in ("failed", "done")
        latest = (
            read(folder / "latest.json") if (folder / "latest.json").exists() else {}
        )
        near = latest.get("job_id") == JOB and latest.get("step", 0) >= STEP - 1000
        now = time.monotonic()
        if now >= due or terminal or (near and due - now > 120):
            if retrieve(digest):
                return
            if terminal:
                raise RuntimeError("registered training ended before this checkpoint")
            due = time.monotonic() + (120 if near else 900)
        if select.select([fd], [], [], max(0, due - time.monotonic()))[0]:
            os.read(fd, 65536)


if __name__ == "__main__":
    wait_for_snapshot()
