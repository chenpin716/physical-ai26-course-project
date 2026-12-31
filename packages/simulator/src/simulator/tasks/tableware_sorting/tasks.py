"""Canonical instructions and target selection for the Advanced task."""

from dataclasses import dataclass
import random


TASK_INSTRUCTIONS = {
    1: "Put the bowl into the green basket.",
    2: "Put all the bowls into the green basket.",
    3: "Put the orange cup into the red basket.",
    4: "Put the white cup into the red basket.",
    5: "Put all the cups into the red basket.",
    6: "Put all the cutlery into the white basket.",
    7: "Sort all tableware into their matching baskets.",
}
TASK_TARGETS = {
    1: ("bowl_1",),
    2: ("bowl_1", "bowl_2"),
    3: ("orange_cup",),
    4: ("white_cup",),
    5: ("orange_cup", "white_cup"),
    6: ("knife", "fork"),
}
GRAY_BOWL_TASK_ID = 8
GRAY_BOWL_INSTRUCTION = "Put the gray bowl into the green basket."
KNIFE_TASK_ID = 9
KNIFE_INSTRUCTION = "Put the knife into the white basket."
FORK_TASK_ID = 10
FORK_INSTRUCTION = "Put the fork into the white basket."
EVAL_INSTRUCTIONS = {
    **TASK_INSTRUCTIONS,
    GRAY_BOWL_TASK_ID: GRAY_BOWL_INSTRUCTION,
    KNIFE_TASK_ID: KNIFE_INSTRUCTION,
    FORK_TASK_ID: FORK_INSTRUCTION,
}


def evaluation_task_id(episode: int) -> int:
    return episode % len(EVAL_INSTRUCTIONS) + 1


SUPPLEMENT_FULL_MODE = "full_cups_cutlery"
TASK_MODES = {
    "benchmark": tuple(EVAL_INSTRUCTIONS),
    # kN: every task with exactly N target objects (datagen only; the official benchmark uses "benchmark").
    "k1": (1, 3, 4, GRAY_BOWL_TASK_ID, KNIFE_TASK_ID, FORK_TASK_ID),
    "k2": (2, 5, 6),
    "k6": (7,),
    "full": (7,),
    "cups": (5,),
    "bowls": (2,),
    "cutlery": (6,),
    SUPPLEMENT_FULL_MODE: (7,),
    "all": tuple(TASK_INSTRUCTIONS),
    "gray_bowl": (GRAY_BOWL_TASK_ID,),
    "knife": (KNIFE_TASK_ID,),
    "fork": (FORK_TASK_ID,),
}
OBJECT_GROUPS = (("bowl_1", "bowl_2"), ("white_cup", "orange_cup"), ("knife", "fork"))
ALL_OBJECTS = tuple(name for group in OBJECT_GROUPS for name in group)
INTERACTIVE_TARGETS = {
    **TASK_TARGETS,
    7: ALL_OBJECTS,
    GRAY_BOWL_TASK_ID: ("bowl_2",),
    KNIFE_TASK_ID: ("knife",),
    FORK_TASK_ID: ("fork",),
}


@dataclass(frozen=True)
class TablewarePlan:
    task_id: int
    targets: tuple[str, ...]
    visible: tuple[str, ...]

    @property
    def instruction(self) -> str:
        if self.task_id == GRAY_BOWL_TASK_ID:
            return GRAY_BOWL_INSTRUCTION
        if self.task_id == KNIFE_TASK_ID:
            return KNIFE_INSTRUCTION
        if self.task_id == FORK_TASK_ID:
            return FORK_INSTRUCTION
        return TASK_INSTRUCTIONS[self.task_id]


def make_plan(task_id: int, rng: random.Random, *, paired_full: bool = False) -> TablewarePlan:
    if task_id == 7:
        if paired_full:
            targets = [rng.choice(OBJECT_GROUPS[0]), *OBJECT_GROUPS[1], *OBJECT_GROUPS[2]]
        else:
            targets = [rng.choice(group) for group in OBJECT_GROUPS]
            remaining = [name for name in ALL_OBJECTS if name not in targets]
            targets.extend(rng.sample(remaining, rng.randrange(3)))
        rng.shuffle(targets)
        return TablewarePlan(task_id, tuple(targets), tuple(targets))
    if task_id == GRAY_BOWL_TASK_ID:
        visible = tuple(name for name in ALL_OBJECTS if name != "bowl_1")
        return TablewarePlan(task_id, ("bowl_2",), visible)
    if task_id == KNIFE_TASK_ID:
        return TablewarePlan(task_id, ("knife",), ALL_OBJECTS)
    if task_id == FORK_TASK_ID:
        return TablewarePlan(task_id, ("fork",), ALL_OBJECTS)

    targets = list(TASK_TARGETS[task_id])
    rng.shuffle(targets)
    visible = tuple(name for name in ALL_OBJECTS if task_id != 1 or name != "bowl_2")
    return TablewarePlan(task_id, tuple(targets), visible)
