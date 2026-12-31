"""Private socket pair. The policy receives only prompted RGB, raw wrist, joints and text."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import numpy as np

HORIZON = 8
SHAPE = (480, 640, 3)
SIZE = int(np.prod(SHAPE))


def receive(s, n):
    buf = bytearray(n)
    view = memoryview(buf)
    while view:
        k = s.recv_into(view)
        if not k:
            raise EOFError("inference worker closed")
        view = view[k:]
    return buf


def signal(s, **data):
    b = json.dumps(data, allow_nan=False).encode()
    if len(b) > 2048:
        raise ValueError("invalid message")
    s.sendall(len(b).to_bytes(4, "little") + b)


def read(s):
    n = int.from_bytes(receive(s, 4), "little")
    if not 0 < n <= 2048:
        raise ValueError("invalid length")
    return json.loads(receive(s, n))


class Client:
    def __init__(self, python, payload, base, checkpoints):
        self.latency_ms = []
        self.s, child = socket.socketpair()
        self.s.settimeout(600)
        with child:
            self.proc = subprocess.Popen(
                [
                    str(python),
                    str(Path(__file__).resolve()),
                    str(child.fileno()),
                    str(base),
                    str(checkpoints),
                ],
                pass_fds=(child.fileno(),),
                cwd=payload,
                env=dict(
                    os.environ,
                    PYTHONPATH=os.pathsep.join(
                        [str(payload), str(Path.home() / "tf_fork")]
                    ),
                    HF_HUB_OFFLINE="1",
                    TOKENIZERS_PARALLELISM="false",
                ),
            )
        if read(self.s) != {"loaded": True}:
            raise RuntimeError("model unavailable")

    def start(self, name, seed, digest):
        signal(self.s, model=name, seed=seed)
        if read(self.s) != {"sha": digest}:
            raise ValueError("wrong checkpoint")

    def action(self, front, wrist, q, command):
        if (
            any(x.shape != SHAPE or x.dtype != np.uint8 for x in (front, wrist))
            or q.shape != (9,)
            or not np.isfinite(q).all()
        ):
            raise ValueError("wrong policy observation")
        from time import perf_counter

        start = perf_counter()
        signal(self.s, q=q.tolist(), command=command)
        self.s.sendall(memoryview(np.ascontiguousarray(front)))
        self.s.sendall(memoryview(np.ascontiguousarray(wrist)))
        reply = read(self.s)
        a = np.asarray(reply["action"], dtype=np.float32)
        grip = np.asarray(reply["grip"], dtype=np.float32)
        if grip.shape != (HORIZON,) or not np.isfinite(grip).all():
            raise ValueError("invalid grip horizon")
        if a.shape != (3, 8) or not np.isfinite(a).all():
            raise ValueError("invalid action estimates")
        self.latency_ms.append((perf_counter() - start) * 1000)
        return a, grip

    def close(self):
        self.s.close()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=30)


def serve(s, base, checkpoints):
    import torch
    from tuning.data import STATE, FRONT, WRIST, load
    from tuning.model import build, load_adapter
    from tuning.epochs import milestones
    from hybrid.vision import COMMANDS

    torch.set_num_threads(1)
    torch.manual_seed(1217450)
    p = build(base)
    p.config.gradient_checkpointing = False
    p.model.gradient_checkpointing_disable()
    p.config.device = "cuda"
    p = p.to("cuda").eval()
    active = None
    previous_command = None
    allowed = set(milestones(6924).values())
    if checkpoints.parent.name == "adv45-pi05-c1-r1":
        allowed = {"final"}
    signal(s, loaded=True)
    while True:
        try:
            msg = read(s)
        except EOFError:
            return
        if "model" in msg:
            name = msg["model"]
            if name not in allowed:
                raise ValueError("unregistered adapter")
            folder = checkpoints / name
            if load(folder / "checkpoint.json")["step"] != (
                150
                if name == "final"
                else {v: k for k, v in milestones(6924).items()}[name]
            ):
                raise ValueError("unexpected step")
            if name != active:
                pre, post = load_adapter(p, folder)
                p.eval()
                active = name
            torch.manual_seed(msg["seed"])
            p.reset()
            previous_command = None
            signal(s, sha=load(folder / "checkpoint.json")["adapter_sha"])
            continue
        if not active or msg["command"] not in COMMANDS:
            raise ValueError("unexpected policy query")
        if previous_command != msg["command"]:
            p.reset()
            previous_command = msg["command"]
        views = {
            k: torch.frombuffer(receive(s, SIZE), dtype=torch.uint8)
            .view(*SHAPE)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .div_(255)
            for k in (FRONT, WRIST)
        }
        with torch.inference_mode():
            x = pre(
                {
                    **views,
                    STATE: torch.tensor([msg["q"]], dtype=torch.float32),
                    "task": [msg["command"]],
                }
            )
            x = {k: v.to("cuda") for k, v in x.items() if torch.is_tensor(v)}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                raw = p.predict_action_chunk(x)
            action = post(raw[:, :HORIZON].float().cpu())[0]
            if action.shape != (HORIZON, 8) or not torch.isfinite(action).all():
                raise ValueError("invalid decoder output")
            signal(s, action=action[:3].tolist(), grip=action[:, 7].tolist())


if __name__ == "__main__":
    if os.getenv("EXPCTL_STAGE") != "adv45-table":
        raise RuntimeError("expctl evaluation required")
    with socket.socket(fileno=int(sys.argv[1])) as sock:
        serve(sock, Path(sys.argv[2]), Path(sys.argv[3]))
