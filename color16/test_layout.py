from itertools import product, combinations
from collections import Counter
import pytest
from color16.layout import sample, BINS, SLOTS, L
from color16.controller import Episode


def test_all_counts():
    for counts in product(range(5), repeat=4):
        if not sum(counts):
            continue
        scene = sample(*counts)
        assert scene.valid()
        assert scene.margin() >= 0.004
        assert len(scene.poses()) == sum(counts)
        assert Counter(i.color for i in scene.items()) == Counter(
            dict(zip(("black", "gray", "orange", "white"), counts))
        )
        for item in scene.items():
            assert scene.poses()[item.uid][2] == pytest.approx(
                L.TABLE_Z + 0.034 * item.level
            )


def test_slot_contract():
    for name, (x, y) in SLOTS.items():
        cup = name.split("/")[1] in ("orange", "white")
        cx, cy, w, h = BINS["red" if cup else "green"]
        hx, hy = L.CUP_HALF if cup else (L.BOWL_RADIUS,) * 2
        assert abs(cx - x) + hx + 0.020 <= w / 2
        assert abs(cy - y) + hy + 0.020 <= h / 2
    for (x, y), (u, v) in combinations(SLOTS.values(), 2):
        assert abs(x - u) > 0.102 or abs(y - v) > 0.132
    e = Episode(sample(4, 4, 4, 4).items())
    used = set()
    while e.queue:
        c = e.cue()
        assert c.slot in SLOTS and (c.slot, c.level) not in used
        used.add((c.slot, c.level))
        e.confirm_pick(c.uid)
        e.confirm_place(c.uid, c.slot, c.level, True)
    assert len(used) == 16


def test_randomization_and_limits():
    a = sample(4, 4, 4, 4)
    assert a.poses() == sample(4, 4, 4, 4).poses()
    assert a.poses() != sample(4, 4, 4, 4, seed=17).poses()
    for n in (-1, 0, 5, True, 1.5):
        with pytest.raises(ValueError):
            sample(n, 0, 0, 0)


def test_bowls_and_cups_intermixed_across_one_to_four_mixed_stacks():
    # Verify 1-4 mixed-color bowl stacks are NOT stuck at fixed anchors or left-only.
    configs = [
        ((2, 2, 2, 2), {"columns": [("black", "gray", "black", "gray")]}),
        ((4, 4, 4, 4), {"columns": [("black", "gray", "black", "gray"), ("gray", "black", "gray", "black")]}),
        ((3, 3, 2, 2), {"columns": [("black", "gray"), ("gray", "black"), ("black", "gray")]}),
        ((4, 4, 2, 2), {"columns": [("black", "gray"), ("gray", "black"), ("black", "gray"), ("gray", "black")]}),
    ]
    for counts, stacks in configs:
        bowl_xs = []
        cup_xs = []
        for s in range(25):
            sc = sample(*counts, seed=500 + s, stacks=stacks)
            assert sc.valid() and sc.margin() >= 0.004
            for obj, x, y in sc.rows:
                (bowl_xs if obj.category == "bowls" else cup_xs).append(x)
        # Both bowls and cups must span left and right halves of the table.
        assert min(bowl_xs) < 6.85 and max(bowl_xs) > 7.15
        assert min(cup_xs) < 6.85 and max(cup_xs) > 7.15
