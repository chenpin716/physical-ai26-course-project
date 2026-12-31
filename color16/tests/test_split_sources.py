from collections import Counter
from itertools import product
import pytest
from color16.controller import Item, plan, Episode
from color16.layout import sample, partitions, source_options, SLOTS
from color16.demonstration import compile_scene


def test_four_shapes_per_colour():
    assert set(partitions(4)) == {(4,), (3, 1), (2, 2), (2, 1, 1), (1, 1, 1, 1)}
    for colour in ("black", "gray"):
        for heights in partitions(4):
            first = colour == "black"
            args = (4, 0, 2, 2) if first else (0, 4, 2, 2)
            stacks = (heights, ()) if first else ((), heights)
            s = sample(*args, stacks=stacks)
            assert s.valid() and len(s.items()) == 8
            actual = [len(o.names) for o, _, _ in s.rows if o.category == "bowls"]
            assert sorted(actual, reverse=True) == list(heights)
            transfers = compile_scene(s)
            ranks = {t.pick.uid: i for i, t in enumerate(transfers)}
            for o, _, _ in s.rows:
                assert [ranks[n] for n in o.names] == sorted(
                    [ranks[n] for n in o.names], reverse=True
                )
            assert sum(t.place.text == "Stack the bowl." for t in transfers) == 3


def test_all_supported_templates_keep_counts():
    for counts in product(range(5), repeat=4):
        if not sum(counts):
            continue
        options = list(source_options(*counts))
        assert options
        for shape in options:
            s = sample(*counts, stacks=shape)
            assert s.valid() and s.margin() >= 0.004 and len(s.poses()) == sum(counts)
            assert Counter(o.color for o in s.items()) == Counter(
                dict(zip(("black", "gray", "orange", "white"), counts))
            )
            assert tuple(
                sorted(len(o.names) for o, _, _ in s.rows if o.category == "bowls")
            ) == tuple(sorted(shape[0] + shape[1]))


def test_varied_reproducible_and_no_fallback():
    for seed in range(12):
        a = sample(4, 4, 2, 2, seed=seed, stacks="varied")
        assert a.poses() == sample(4, 4, 2, 2, seed=seed, stacks="varied").poses()
    with pytest.raises(ValueError, match="no validated template"):
        sample(4, 4, 4, 4, stacks=((1, 1, 1, 1), (1, 1, 1, 1)))
    for shape in [((True,), ()), ((2, 0), ()), ((1,), ())]:
        with pytest.raises(ValueError):
            sample(2, 0, 0, 0, stacks=shape)


def test_independent_columns_not_global_levels():
    rows = [
        Item("single", "black", 7.0, 2.925),
        Item("base", "black", 7.24, 2.925),
        Item("top", "black", 7.24, 2.925, 1),
    ]
    ids = [i.uid for i in plan(rows)]
    assert ids.index("top") < ids.index("base")
    with pytest.raises(ValueError):
        plan(rows[::2])
    # Both colours may independently expose four single bowls to the planner.
    items = [
        Item(f"{c}{i}", c, 6.68 + i * 0.19, y)
        for c, y in (("black", 2.91), ("gray", 3.08))
        for i in range(4)
    ]
    assert len(plan(items)) == 8


def test_outer_white_order_has_no_reused_slot():
    items = sample(0, 0, 0, 4).items()
    assert Episode(items).cue().slot == "slot/white/0"
    ep = Episode(items, outer_white_first=True)
    for i in (3, 2, 1, 0):
        cue = ep.cue()
        ep.confirm_pick(cue.uid)
        assert ep.cue().target == f"slot/white/{i}" and cue.slot in SLOTS
        ep.confirm_place(cue.uid, cue.slot, 0, True)


@pytest.mark.parametrize(
    "n,expected", [(1, [3]), (2, [3, 1]), (3, [3, 2, 1]), (4, [3, 2, 1, 0])]
)
def test_pair_spacing_preserves_full_capacity(n, expected):
    scene = sample(1, 1, 2, n)
    ts = compile_scene(scene, outer_white_first=True, space_white_pair=True)
    white = [t.place.target for t in ts if t.place.uid.startswith("white_")]
    assert white == [f"slot/white/{i}" for i in expected]
    if n == 2:
        assert abs(SLOTS[white[0]][0] - SLOTS[white[1]][0]) == pytest.approx(0.212)
