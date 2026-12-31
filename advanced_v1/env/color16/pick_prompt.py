"""Optional RGB prompt ablation for offline frames and policy query batches."""

import numpy as np
from color16.controller import frame


class PickPrompt:
    """One per lane. A caller must explicitly distinguish occlusion from ambiguity.

    Inference should call render at actual policy query frames, not every physics tick.
    Place and Stack always require a destination. Never carry pixels over to the next frame.
    """

    def __init__(self):
        self._acquired = None

    def render(self, rgb, episode, masks, *, occluded=False):
        cue = episode.cue()
        key = (episode, episode.revision, cue)
        if key != self._acquired:
            self._acquired = None
        if cue is None:
            raise ValueError("no active task")
        if occluded:
            if self._acquired != key or episode.held or cue.target in masks:
                raise ValueError("cannot continue without verified target")
            return frame(rgb, cue, {}, enabled=False), "occluded"
        self._acquired = None
        image = frame(rgb, cue, masks)
        if not episode.held:
            self._acquired = key
        return image, "marked"


def prepare(obs, episodes, mappings, gates, occluded):
    """Active lanes only. All-or-nothing update for a batch."""
    import torch
    from copy import copy

    src = obs["front"]
    if (
        src.dtype != torch.uint8
        or src.ndim != 4
        or src.shape[-1] != 3
        or not len(src)
        or any(len(arg) != len(src) for arg in (episodes, mappings, gates, occluded))
        or len(set(gates)) != len(gates)
    ):
        raise ValueError("expected independent gates for active uint8 RGB lanes")
    trial = [copy(g) for g in gates]
    values = [
        gate.render(rgb, ep, masks, occluded=blocked)
        for gate, rgb, ep, masks, blocked in zip(
            trial, src.detach().cpu().numpy(), episodes, mappings, occluded
        )
    ]
    images = torch.from_numpy(np.stack([v[0] for v in values])).to(src.device)
    for gate, updated in zip(gates, trial):
        gate._acquired = updated._acquired
    return {
        **obs,
        "front": images,
        "task_description": [ep.cue().text for ep in episodes],
    }, [v[1] for v in values]
