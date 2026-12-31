import torch
from color16.expert import table_bowl, cup_descent_ready
from color16.layout import L


def test_bottom_bowl_guard_with_measured_speeds():
    z = L.TABLE_Z + torch.tensor([0., 0., L.BOWL_STACK_STEP, 0.])
    enabled = table_bowl(torch.tensor([True, True, True, False]), z)
    speed = torch.tensor([.330, .278, .330, .330])
    ready = torch.ones(4, dtype=torch.bool)
    assert cup_descent_ready(ready, enabled, speed, torch.tensor(34), 110).tolist() == [
        False, True, True, True
    ]
