"""Full-motion front RGB input path. No stage labels or simulation state."""

from pathlib import Path
import json
import torch
from data46 import VERSION, model_input
from prompt61 import Prompt
from support69 import Support, VERSION as MASK_VERSION
from learning46 import sha


def check_recipe(recipe):
    if (
        recipe["version"] != VERSION
        or recipe["mask_version"] != MASK_VERSION
        or recipe["renderer_sha"] != sha(Path(__file__).with_name("support69.py"))
    ):
        raise ValueError("wrong stack renderer")


class Online:
    def __init__(self, recipe):
        check_recipe(recipe)
        self.support = Support()

    def prepare(self, front, wrist, q, g):
        g, prompted = self.support.paint(front, g)
        return g, self.inputs(g, prompted, wrist, q)

    @staticmethod
    def inputs(g, prompted, wrist, q):
        return model_input(
            torch.from_numpy(prompted[None]),
            torch.from_numpy(wrist[None]),
            torch.as_tensor(q)[None],
            [g.cue.text],
        )


class PolicyPrompt(Prompt):
    """One RGB-selected transfer. Feed the result into the checkpoint preprocessor."""

    def __init__(self, item, pick, placed, checkpoint):
        super().__init__(item, pick, placed)
        self.online = Online(json.loads((Path(checkpoint) / "recipe.json").read_text()))

    def observe(self, tick, front, q, previous_grip):
        guide, _ = super().observe(tick, front, q, previous_grip)
        return self.online.support.paint(front, guide)

    def observation(self, tick, front, wrist, q, previous_grip):
        guide, prompted = self.observe(tick, front, q, previous_grip)
        return guide, self.online.inputs(guide, prompted, wrist, q)
