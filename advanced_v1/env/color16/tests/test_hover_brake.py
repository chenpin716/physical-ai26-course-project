import torch
from color16.cup_brake import hover_adjustment


def test_hover_damps_only_downward_motion_near_cup():
    z = torch.tensor([.31, .275, .24, .23, .22, .22])
    vz = torch.tensor([-.3, -.2, -.2, -.5, 0., .3])
    torch.testing.assert_close(hover_adjustment(z, vz), torch.tensor([0., .006, .012, .018, 0., 0.]))
