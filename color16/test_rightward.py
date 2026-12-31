from color16.layout import sample
from color16.demonstration import compile_scene


def test_same_slots_increasing():
    for n in range(1, 5):
        scene = sample(2, 2, 2, n)
        old = compile_scene(scene, outer_white_first=True)
        new = compile_scene(scene, outer_white_first=True, white_rightward=True)
        assert [t.pick.uid for t in new] == [t.pick.uid for t in old]
        assert [t.place.slot for t in new if t.pick.uid.startswith("white")] == [
            f"slot/white/{i}" for i in range(4 - n, 4)
        ]
        assert sorted(t.place.slot for t in old) == sorted(t.place.slot for t in new)
