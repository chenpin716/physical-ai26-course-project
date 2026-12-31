from unittest.mock import Mock
from itertools import permutations
import numpy as np
import pytest
import torch
from color16.controller import Episode, Item, PolicyBridge, plan, frame
from color16.overlay import slot_mask
from scripts.sadp.dp_planner import BitmaskDPPlanner, SceneObject


def full():
    return [
        Item(f"{color}{i}", color, x + (i * 0.1 if cup else 0), 2.95, 0 if cup else i)
        for color, x, cup in [
            ("gray", 7.07, False),
            ("black", 6.93, False),
            ("white", 7.18, True),
            ("orange", 6.52, True),
        ]
        for i in range(4)
    ]


@pytest.mark.parametrize("mode", ["fixed", "dp"])
def test_capacity(mode):
    e = Episode(full(), mode)
    seen = set()
    texts = set()
    while e.queue:
        o = e.queue[0]
        c = e.cue()
        texts.add(c.text)
        assert c.target == o.uid
        if o.kind == "bowl":
            assert o.level == 3 - c.level
        e.confirm_pick(o.uid)
        d = e.cue()
        texts.add(d.text)
        assert d.target == (e.placed[o.color][-1] if d.level else d.slot)
        assert (d.slot, d.level) not in seen
        seen.add((d.slot, d.level))
        e.confirm_place(o.uid, d.slot, d.level, True)
    assert len(seen) == 16 and e.cue() is None
    assert texts == {
        "Pick the cup.",
        "Pick the bowl.",
        "Stack the bowl.",
        "Place the cup.",
        "Place the bowl.",
    }


def test_exact():
    objs = full()[8:13]
    geo = BitmaskDPPlanner()
    scenes = [SceneObject(o.uid, o.x, o.y, 0.093) for o in objs]

    def cost(order):
        mask = (1 << len(objs)) - 1
        total = 0
        for o in order:
            i = objs.index(o)
            total += geo.step_cost(i, mask, scenes)
            mask ^= 1 << i
        return total

    assert cost(plan(objs)) == pytest.approx(min(map(cost, permutations(objs))))


def test_fail_closed():
    e = Episode(full()[8:10])
    c = e.cue()
    with pytest.raises(ValueError):
        e.confirm_pick("other")
    e.confirm_pick(c.uid)
    for s, level, ok in [("other", 0, True), (c.slot, 1, True), (c.slot, 0, False)]:
        with pytest.raises(ValueError):
            e.confirm_place(c.uid, s, level, ok)
    e.dropped()
    assert e.cue() == c and not e.placed
    with pytest.raises(ValueError):
        plan(full()[:2] * 2)
    with pytest.raises(ValueError):
        plan(full()[1:3])


def test_batch():
    torch.manual_seed(42)
    front = torch.randint(0, 256, (2, 32, 48, 3), dtype=torch.uint8)
    obs = dict(front=front, wrist=front.clone(), joint_pos=torch.zeros((2, 9)))
    lanes = [Episode(full()[8:9]) for _ in range(2)]
    masks = [{"white0": slot_mask((32, 48), (x, 12), 8)} for x in (5, 30)]
    policy = Mock()
    bridge = PolicyBridge(policy)
    out = bridge.prepare(obs, lanes, masks)
    assert out["task_description"] == ["Pick the cup."] * 2
    for i in range(2):
        assert np.array_equal(
            out["front"][i].numpy(), frame(front[i].numpy(), lanes[i].cue(), masks[i])
        )
    assert torch.equal(front, obs["wrist"]) and out["wrist"] is obs["wrist"]
    assert out["joint_pos"] is obs["joint_pos"]
    bridge.prepare(obs, lanes, masks)
    assert policy.reset.call_count == 1
    lanes[1].confirm_pick("white0")
    with pytest.raises(ValueError):
        bridge.prepare(obs, lanes, masks)
    masks[1]["slot/white/0"] = masks[1]["white0"]
    bridge.prepare(obs, lanes, masks)
    policy.reset.assert_called_with([1])
    assert torch.equal(bridge.prepare(obs, lanes, [{}, {}], False)["front"], front)
