import pytest

from color16.controller import Item, plan
from color16.demonstration import ASSETS, compile_scene
from color16.layout import column_options, sample


def test_all_four_bowl_colour_orders_and_stack_partitions():
    for b in range(5):
        counts = (b, 4 - b, 2, 2)
        for columns in column_options(*counts):
            scene = sample(*counts, stacks={"columns": columns})
            transfers = compile_scene(scene)
            ranks = {t.pick.uid: i for i, t in enumerate(transfers)}
            for o, x, y in scene.rows:
                assert [ranks[n] for n in o.names] == sorted(
                    [ranks[n] for n in o.names], reverse=True
                )
            placed = {}
            for t in transfers:
                if t.pick.text != "Pick the bowl.":
                    continue
                colour = t.pick.uid.split("_")[0]
                previous = placed.setdefault(colour, [])
                assert t.place.slot == f"slot/{colour}/0"
                assert t.place.level == len(previous)
                if previous:
                    assert t.place.text == "Stack the bowl."
                    assert t.place.target == ASSETS[t.support] == previous[-1]
                else:
                    assert t.place.text == "Place the bowl."
                    assert t.place.target == t.place.slot and t.support == -1
                previous.append(t.pick.uid)


@pytest.mark.parametrize("mode", ["fixed", "dp"])
def test_top_must_precede_every_lower_bowl_even_across_colours(mode):
    order = ["black", "gray", "black", "gray"]
    scene = sample(2, 2, 0, 0, stacks={"columns": [order]})
    actions = compile_scene(scene, mode)
    assert [t.pick.uid for t in actions] == ["gray_1", "black_1", "gray_0", "black_0"]
    assert [t.place.target for t in actions] == [
        "slot/gray/0",
        "slot/black/0",
        "gray_1",
        "black_1",
    ]
    with pytest.raises(ValueError, match="source column"):
        plan([Item("a", "black", 7.0, 2.93), Item("b", "gray", 7.0, 2.93)])


def test_all_full_table_column_arrangements():
    shapes = column_options(4, 4, 4, 4)
    assert len(shapes) == len(set(shapes)) == 38
    for cols in shapes:
        s = sample(4, 4, 4, 4, stacks={"columns": cols})
        assert s.valid() and len(s.items()) == 16
        assert sorted(len(col) for col in cols) == [4, 4]


@pytest.mark.parametrize(
    "columns", [[[]], [["white"]], [["black"] * 5], [["black", "gray", "gray"]]]
)
def test_no_malformed_or_silent_recolour(columns):
    with pytest.raises(ValueError):
        sample(2, 2, 1, 1, stacks={"columns": columns})
