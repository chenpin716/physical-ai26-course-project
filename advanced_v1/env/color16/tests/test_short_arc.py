import torch
from color16.expert import short_arc_yaw


def test_short_arc_keeps_close_targets_and_joint_limits():
    yaw = torch.deg2rad(torch.tensor([225., -135., 225., 225., 45., 225.]))
    current = torch.full_like(yaw, torch.pi / 2)
    wrist = torch.tensor([1.81, 1.81, 2.3, 1.81, 1.81, 1.81])
    turn = torch.deg2rad(torch.tensor([35., 35., 35., 35., 35., -35.]))
    limits = torch.tensor([[-2.897, 2.897]]).expand(6,2)
    distance = torch.tensor([.81, .81, .81, .40, .81, .81])
    result = short_arc_yaw(yaw, current, wrist, turn, limits, distance)
    torch.testing.assert_close(torch.rad2deg(result), torch.tensor([45.,45.,225.,225.,45.,225.]))
