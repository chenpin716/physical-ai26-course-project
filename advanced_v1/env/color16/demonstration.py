"""Color16 expert planning only. Simulator UIDs must never be policy inputs."""

from dataclasses import dataclass

from color16.controller import Cue, Episode, KINDS
from color16.layout import SLOTS

ASSETS = tuple(f"{color}_{i}" for color in KINDS for i in range(4))


@dataclass(frozen=True)
class Transfer:
    pick: Cue
    place: Cue
    support: int  # index in ASSETS, -1 for basket floor

    def cue(self, phase):
        # The existing expert completes lifting at the end of phase 3.
        if type(phase) is not int or not 0 <= phase <= 7:
            raise ValueError("unknown expert phase")
        return self.pick if phase < 4 else self.place


def compile_scene(scene, mode="dp", *, outer_white_first=False, space_white_pair=False, white_rightward=False, full_row_outward=False, orange_row_outward=False, travel_weight=0.0):
    """Compile desired transfers, not observed successes. Use the same cues as inference."""
    items = scene.items()
    if not items or not scene.valid():
        raise ValueError("invalid source layout")
    for obj in items:
        if obj.uid not in ASSETS or not obj.uid.startswith(obj.color + "_"):
            raise ValueError("unknown asset")
    state = Episode(
        items,
        mode,
        outer_white_first=outer_white_first,
        space_white_pair=space_white_pair,
        white_rightward=white_rightward,
        full_row_outward=full_row_outward,
        orange_row_outward=orange_row_outward,
        travel_weight=travel_weight,
    )
    result = []
    while (pick := state.cue()) is not None:
        state.confirm_pick(pick.uid)
        place = state.cue()
        support = ASSETS.index(place.target) if place.level else -1
        result.append(Transfer(pick, place, support))
        state.confirm_place(place.uid, place.slot, place.level, stable=True)
    return tuple(result)


def batch_targets(
    scenes, mode="dp", *, outer_white_first=False, space_white_pair=False, white_rightward=False, full_row_outward=False, orange_row_outward=False, travel_weight=0.0
):
    """Padded expert tables. Only the prefix up to count is active per lane."""
    plans = tuple(
        compile_scene(
            scene,
            mode,
            outer_white_first=outer_white_first,
            space_white_pair=space_white_pair,
            white_rightward=white_rightward,
            full_row_outward=full_row_outward,
            orange_row_outward=orange_row_outward,
            travel_weight=travel_weight,
        )
        for scene in scenes
    )
    if not plans:
        raise ValueError("empty collection batch")

    def padded(row, default):
        return row + [default] * (len(ASSETS) - len(row))

    targets = [[t.pick.uid for t in plan] for plan in plans]
    return plans, dict(
        targets=targets,
        count=[len(row) for row in targets],
        order=[padded([ASSETS.index(uid) for uid in row], 0) for row in targets],
        visible=[[uid in row for uid in ASSETS] for row in targets],
        slots=[
            padded([SLOTS[t.place.slot] for t in plan], (0.0, 0.0)) for plan in plans
        ],
        support=[padded([t.support for t in plan], -1) for plan in plans],
    )
