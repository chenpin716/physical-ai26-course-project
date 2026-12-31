import numpy as np
import pytest
import torch
from color16.controller import Episode, Item
from color16.pick_prompt import PickPrompt, prepare


def episode():
    return Episode([Item("a", "gray", 7.0, 2.9)])


def test_no_stale_pixels_or_unconfirmed_transitions():
    e = episode()
    g = PickPrompt()
    rgb = np.zeros((16, 16, 3), np.uint8)
    masks = {"a": np.ones((16, 16), bool)}
    with pytest.raises(ValueError):
        g.render(rgb, e, {}, occluded=True)
    image, tag = g.render(rgb, e, masks)
    assert tag == "marked" and image.any()
    assert not g.render(rgb, e, {}, occluded=True)[0].any()
    with pytest.raises(ValueError):
        g.render(rgb, e, {})
    with pytest.raises(ValueError):
        g.render(rgb, e, {}, occluded=True)
    g.render(rgb, e, masks)
    e.confirm_pick("a")
    with pytest.raises(ValueError):
        g.render(rgb, e, {}, occluded=True)
    e.dropped()
    with pytest.raises(ValueError):
        g.render(rgb, e, {}, occluded=True)
    g.render(rgb, e, masks)
    with pytest.raises(ValueError):
        g.render(rgb, episode(), {}, occluded=True)


def test_independent_lanes_and_offline_parity():
    e = [episode(), episode()]
    g = [PickPrompt(), PickPrompt()]
    rgb = torch.zeros((2, 16, 16, 3), dtype=torch.uint8)
    obs = {"front": rgb, "wrist": rgb}
    masks = {"a": np.ones((16, 16), bool)}
    with pytest.raises(ValueError):
        prepare(obs, e, [masks, {}], g, [False, False])
    with pytest.raises(ValueError):
        prepare(obs, e, [{}, masks], g, [True, False])
    prepare(obs, e, [masks, masks], g, [False, False])
    out, tags = prepare(obs, e, [{}, masks], g, [True, False])
    assert tags == ["occluded", "marked"] and out["wrist"] is rgb
    assert not out["front"][0].any()
    assert np.array_equal(
        out["front"][1].numpy(), PickPrompt().render(rgb[1].numpy(), e[1], masks)[0]
    )
