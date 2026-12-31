import torch
from color16.expert import cup_descent_ready, aim_descent_ready


def test_cup_speed_only_delays_fast_transitions_before_timeout():
    ready = torch.tensor([True, True, True, False, True])
    cup = torch.tensor([True, True, False, True, True])
    speed = torch.tensor([.352, .293, .334, .1, .36])
    steps = torch.tensor([46, 38, 39, 60, 110])
    assert cup_descent_ready(ready, cup, speed, steps, 110).tolist() == [
        False, True, True, False, True
    ]


def test_aim_descent_requires_xy_alignment_and_low_speed():
    ready = torch.tensor([True, True, True, True, False])
    xy_err = torch.tensor([0.020, 0.006, 0.006, 0.025, 0.004])
    speed = torch.tensor([0.10, 0.15, 0.30, 0.40, 0.05])
    steps = torch.tensor([30, 30, 30, 108, 30])
    assert aim_descent_ready(ready, xy_err, speed, steps, 110).tolist() == [
        False, True, False, True, False
    ]
