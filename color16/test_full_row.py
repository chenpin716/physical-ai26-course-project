import pytest
from color16.layout import sample
from color16.demonstration import compile_scene


@pytest.mark.parametrize("orange,white", [(4,4), (4,2), (2,4), (2,2), (3,1)])
def test_full_row(orange, white):
    scene = sample(2, 2, orange, white, seed=42)
    opts = dict(outer_white_first=True, white_rightward=True)
    old = compile_scene(scene, **opts)
    new = compile_scene(scene, full_row_outward=True, **opts)
    assert [x.pick.uid for x in new] == [x.pick.uid for x in old]
    for color, count in (("orange", orange), ("white", white)):
        def columns(seq):
            return [int(t.place.slot[-1]) for t in seq if t.pick.uid.startswith(color)]
        assert columns(new) == ([1, 0, 2, 3] if count == 4 else columns(old))
    assert [t for t in old if 'bowl' in t.place.text] == [t for t in new if 'bowl' in t.place.text]
