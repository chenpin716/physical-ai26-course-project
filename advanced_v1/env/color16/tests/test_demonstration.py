import itertools
import math

import pytest

from color16.demonstration import ASSETS, batch_targets, compile_scene
from color16.layout import SLOTS, sample


@pytest.mark.parametrize("mode", ["fixed", "dp"])
def test_full_and_sparse_lanes(mode):
    full = sample(4, 4, 4, 4, seed="42/0/0")
    sparse = sample(0, 2, 0, 1, seed="42/1/0")
    plans, table = batch_targets([full, sparse], mode)
    assert table["count"] == [16, 3]
    assert len(set(table["order"][0])) == 16
    assert table["support"][1][3:] == [-1] * 13
    assert sum(table["visible"][1]) == 3
    for lane, plan in enumerate(plans):
        by_color = {}
        cups = set()
        for i, t in enumerate(plan):
            name = t.pick.uid
            assert (
                ASSETS[table["order"][lane][i]] == name == t.place.uid == t.pick.target
            )
            assert all(t.cue(p) == t.pick for p in range(4))
            assert all(t.cue(p) == t.place for p in range(4, 8))
            color, level = name.split("_")
            previous = by_color.setdefault(color, [])
            xy = table["slots"][lane][i]
            if color in ("black", "gray"):
                assert t.pick.text == "Pick the bowl."
                assert xy == SLOTS[f"slot/{color}/0"]
                assert t.place.level == len(previous)
                if previous:
                    assert int(level) == int(previous[-1].split("_")[1]) - 1
                    assert t.place.text == "Stack the bowl."
                    assert ASSETS[t.support] == previous[-1] == t.place.target
                else:
                    assert t.support == -1 and t.place.target == t.place.slot
                    assert t.place.text == "Place the bowl."
            else:
                assert (
                    t.pick.text == "Pick the cup." and t.place.text == "Place the cup."
                )
                assert xy not in cups and t.support == -1
                assert t.place.target == f"slot/{color}/{len(previous)}"
                cups.add(xy)
            previous.append(name)
        if lane == 0:
            assert len(cups) == 8
            assert (
                min(math.dist(a, b) for a, b in itertools.combinations(cups, 2))
                >= 0.088
            )


def test_reject_empty_and_unknown_phase():
    with pytest.raises(ValueError):
        batch_targets([])
    (transfer,) = compile_scene(sample(1, 0, 0, 0))
    for phase in (-1, 8, True):
        with pytest.raises(ValueError):
            transfer.cue(phase)


def test_placement_report():
    from color16.motion_probe import placement_report
    from color16.layout import L

    plan = compile_scene(sample(2, 2, 1, 1), mode="fixed")
    final = {
        t.place.uid: (
            *SLOTS[t.place.slot],
            L.BASKET_FLOOR_Z + t.place.level * L.BOWL_STACK_STEP,
        )
        for t in plan
    }
    good = placement_report(plan, final)
    assert good["min_cup_gap_m"] == pytest.approx(0.136)
    assert all(
        abs(e["height_m"]) < 1e-6 and e["slot_xy_m"] == 0
        for e in good["errors"].values()
    )
    final["gray_0"] = final["black_0"]
    final["white_0"] = final["orange_0"]
    bad = placement_report(plan, final)
    assert bad["min_cup_gap_m"] == 0
    assert bad["errors"]["gray_0"]["support_xy_m"] == pytest.approx(0.156)
