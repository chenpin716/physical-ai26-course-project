"""One V1 transfer in simulation. No teacher actions, object poses or phase labels."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
import data46
import focus
import foreground
import learning46
import model46
import online69
from hybrid.motion import Box, Load
from hybrid.vision import Reobserve
from projection90 import step as checked_step

PAYLOAD = Path("/mnt/data2tb/adv45-v1-tcp-r2/payload")
INPUTS = (
    data46.FRONT,
    data46.WRIST,
    data46.STATE,
    OBS_LANGUAGE_TOKENS,
    OBS_LANGUAGE_ATTENTION_MASK,
)
STEPS = {20000, 25000, 30000, 35000, 38856}


def runtime():
    hashes = {}
    for line in (PAYLOAD / "inputs.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        hashes[name] = digest
    for module in (focus, foreground, learning46, model46, data46):
        src = Path(module.__file__)
        if learning46.sha(src) != hashes[module.__name__ + ".py"]:
            raise ValueError(f"training module drift: {src}")
    if learning46.FrontFocus is not focus.FrontFocus:
        raise ValueError("stale visual focus class")
    src = PAYLOAD / "dataset.json"
    if learning46.sha(src) != hashes[src.name]:
        raise ValueError("dataset drift")
    spec = json.loads(src.read_text())
    online69.check_recipe(spec)
    if learning46.sha(Path(online69.__file__)) != spec["online_sha"]:
        raise ValueError("online input drift")
    return spec


def check_checkpoint(folder):
    spec = runtime()
    info = json.loads((folder / "checkpoint.json").read_text())
    recipe = json.loads((folder / "recipe.json").read_text())
    if info["step"] not in STEPS or any(recipe.get(k) != v for k, v in spec.items()):
        raise ValueError("checkpoint from another run or step")


def decode_first(raw, post):
    shape = (1, data46.HORIZON, 8)
    if (
        not torch.is_tensor(raw)
        or tuple(raw.shape) != shape
        or not torch.is_floating_point(raw)
        or not torch.isfinite(raw).all()
    ):
        raise Reobserve("invalid Pi0.5 forecast")
    # Normalization uses different bounds at each horizon index.
    chunk = post(raw.detach().float().cpu())
    if chunk.shape != shape or not torch.isfinite(chunk).all():
        raise Reobserve("invalid decoded forecast")
    z = chunk[0, 0].numpy().astype(float)
    if (z[6:] == 0).any():
        raise Reobserve("ambiguous gripper event")
    z[6:] = np.sign(z[6:])
    return z


class Actor:
    @classmethod
    def from_checkpoint(cls, base, folder, device="cuda"):
        if os.getenv("EXPCTL_STAGE") != "adv45-table":
            raise RuntimeError("simulation via expctl only")
        folder = Path(folder)
        check_checkpoint(folder)
        return cls(*model46.deploy(Path(base), folder, device), device, folder)

    def __init__(self, policy, pre, post, device, folder):
        self.policy, self.pre, self.post = policy, pre, post
        self.device, self.folder = torch.device(device), folder
        self.prompt = None

    def begin(self, item, pick, placed, previous_q, *, cue_mode="original"):
        bridge = online69.PolicyPrompt
        self.prompt = None
        if cue_mode == "timed":
            from transition72 import TimedPrompt

            bridge = TimedPrompt
        elif cue_mode == "aligned":
            from cue90 import AlignedPrompt

            bridge = AlignedPrompt
        elif cue_mode != "original":
            raise ValueError("unknown V1 cue mode")
        q = np.asarray(previous_q, dtype=float)
        if q.shape != (9,) or not np.isfinite(q).all():
            raise Reobserve("missing preceding joint observation")
        self.previous_q = q.copy()
        self.grip = 1
        self.command = None
        self.prompt = bridge(item, pick, placed, self.folder)

    @torch.inference_mode()
    def _infer(self, live):
        if set(live) != {data46.FRONT, data46.WRIST, data46.STATE, "task"}:
            raise Reobserve("unexpected model inputs")
        (command,) = live["task"]
        if command != self.command:
            self.policy.reset()
            self.command = command
        batch = self.pre(live)
        # LeRobot adds empty transition fields even on inference observations.
        if batch.get("action") is not None or any(
            not torch.is_tensor(batch.get(k)) for k in INPUTS
        ):
            raise Reobserve("invalid processed observation")
        batch = {k: batch[k].to(self.device) for k in INPUTS}
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            raw = self.policy.predict_action_chunk(batch)
        return decode_first(raw, self.post)

    def act(self, tick, front, wrist, q, boxes, load, *, transit):
        # A rejection ends this transfer. Never consume the rest of an old chunk.
        prompt, self.prompt = self.prompt, None
        if prompt is None:
            raise Reobserve("no active transfer")
        q = np.asarray(q, dtype=float)
        guide, live = prompt.observation(tick, front, wrist, q, self.grip)
        boxes = tuple(boxes)
        if (
            not boxes
            or not all(isinstance(b, Box) for b in boxes)
            or type(transit) is not bool
        ):
            raise Reobserve("missing scene or control mode")
        if load is not None and not isinstance(load, Load):
            raise Reobserve("invalid load")
        if self.grip < 0 and load is None:
            raise Reobserve("missing load for closed gripper")
        z = self._infer(live)
        if z[7] != self.grip:
            picking = guide.cue.text.startswith("Pick ")
            if z[6] < 0 or (z[7] < 0) != picking:
                raise Reobserve("unconfirmed or reversed gripper transition")
        velocity = q[:7] - self.previous_q[:7]
        a = checked_step(q, velocity, z, boxes, load, transit=transit)
        self.previous_q = q.copy()
        self.grip = int(a[7])
        self.prompt = prompt
        return guide, a
