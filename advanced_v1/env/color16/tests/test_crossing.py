import torch
from color16.expert import crossing_ready


def test_delay_only_descending_bowls_crossing_finished_cups():
    start = torch.tensor([[7.450, 2.902]]).repeat(6, 1)
    end = torch.tensor([[6.632, 2.685]]).repeat(6, 1)
    cups = torch.tensor([[[7.384, 2.779], [7.274, 2.774]]]).repeat(6, 1, 1)
    cups[2, :, 0] += .5
    done = torch.ones(6, 2, dtype=torch.bool)
    done[3] = False
    bowl = torch.tensor([True, True, True, True, False, True])
    ready = torch.tensor([True, True, True, True, True, False])
    vz = torch.tensor([-.19, .20, -.19, -.19, -.19, .20])
    assert crossing_ready(ready, bowl, start, end, cups, done, vz).tolist() == [
        False, True, True, True, True, False
    ]
