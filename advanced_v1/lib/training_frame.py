"""Build an uncommitted single-lane pre-action sample for the Color16 collector."""
from copy import copy
import numpy as np

from color16.pick_prompt import PickPrompt


def checked(x, shape, dtype):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    if x.shape != shape or x.dtype != dtype or not np.isfinite(x).all():
        raise ValueError(f"expected finite {shape} {dtype}")
    return x


class Samples:
    def __init__(self, episode):
        self.episode = episode
        self.gate = PickPrompt()
        self.labels = []

    def before_step(self, step, obs, action, masks, *, occluded=False):
        if step != len(self.labels):
            raise ValueError("non-contiguous frame")
        cue = self.episode.cue()
        if cue is None:
            raise ValueError("episode ended")
        # Take copies before Isaac mutates the observation buffers in env.step.
        state = checked(obs["joint_pos"], (9,), np.float32).copy()
        command = checked(action, (8,), np.float32).copy()
        front = checked(obs["front"], (480, 640, 3), np.uint8)
        wrist = checked(obs["wrist"], (480, 640, 3), np.uint8).copy()
        gate = copy(self.gate)
        marked, status = gate.render(front, self.episode, masks, occluded=occluded)
        self.gate = gate
        self.labels.append((cue.uid, cue.target, cue.text, status))
        return {"observation.state": state, "action": command,
                "observation.images.front": marked, "observation.images.wrist": wrist,
                "task": cue.text}

    def verify(self, intervals):
        # Called only after passing the independent checks in check_probe.
        offset = 0
        for segment in intervals:
            stop = segment["stop"]
            expected = tuple(segment[k] for k in ("uid", "target", "text"))
            if segment["start"] != offset or not offset < stop <= len(self.labels):
                raise ValueError("invalid interval")
            if self.labels[offset][3] != "marked" or any(
                row[:3] != expected for row in self.labels[offset:stop]
            ):
                raise ValueError("cue mismatch")
            offset = stop
        if not offset or offset != len(self.labels) or self.episode.cue() is not None:
            raise ValueError("incomplete episode")
