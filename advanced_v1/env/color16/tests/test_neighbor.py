from types import SimpleNamespace as NS

import torch
from color16.expert import avoid_neighbor, rim_exclusions


def transfer(slot, level=0):
    return NS(place=NS(slot="slot/" + slot, level=level))


def test_release_side_and_retry_fallback():
    angles = torch.deg2rad(torch.tensor([30., 90., 210., 300.]))
    handle = torch.deg2rad(torch.tensor([55.]))
    mask = torch.zeros(1, 4, dtype=torch.bool)
    plan = [transfer("gray/0"), transfer("black/0", 1), transfer("white/0"), transfer("white/1")]
    assert avoid_neighbor(plan, 1, angles, handle, mask).tolist() == [[False, False, True, True]]
    prior = rim_exclusions(angles, handle, mask)
    assert avoid_neighbor(plan, 3, angles, handle, prior).tolist() == [[True, True, True, False]]
    assert avoid_neighbor(plan[3:], 0, angles, handle, prior) is prior
    prior[0, 3] = True
    assert torch.equal(avoid_neighbor(plan, 3, angles, handle, prior), prior)
    floor_plan = [transfer("gray/0"), transfer("black/0", 0)]
    assert avoid_neighbor(floor_plan, 1, angles, handle, mask) is mask
    assert avoid_neighbor(floor_plan, 1, angles, handle, mask, floor_guard=True).tolist() == [[False, False, True, True]]
    # Mirror guard: gray/0 avoids -X fingers when black/0 is already occupied.
    gray_plan = [transfer("black/0", 0), transfer("gray/0", 1)]
    assert avoid_neighbor(gray_plan, 1, angles, handle, mask).tolist() == [[True, True, False, False]]
