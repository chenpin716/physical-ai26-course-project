import torch
from color16.cup_brake import aligned_close


def test_only_tighten_grip_transition():
    ready = torch.tensor([True, True, True, False, True])
    vz = torch.tensor([-.12, .04, .02, .02, -.02])
    xy = torch.tensor([.002, .002, .010, .001, .005])
    assert aligned_close(ready, vz, xy).tolist() == [False, True, False, False, True]
