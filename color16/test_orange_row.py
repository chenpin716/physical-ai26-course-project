import pytest
from color16.layout import sample
from color16.demonstration import compile_scene


@pytest.mark.parametrize('orange,white', [(4,4), (4,2), (2,4), (3,3), (0,4)])
def test_only_full_orange_row_moves(orange, white):
    scene = sample(4, 4, orange, white, seed=42)
    options = dict(outer_white_first=True, white_rightward=True)
    old = compile_scene(scene, **options)
    new = compile_scene(scene, orange_row_outward=True, **options)
    assert [t.pick.uid for t in new] == [t.pick.uid for t in old]
    if orange < 4:
        assert new == old
    else:
        for a, b in zip(old, new, strict=True):
            if not a.pick.uid.startswith("orange"):
                assert a == b
        assert [t.place.slot for t in new if t.pick.uid.startswith('orange')] == [
            f'slot/orange/{n}' for n in (1, 0, 2, 3)
        ]
