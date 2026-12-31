import math
import torch
from color16.expert import base_camera_exclusions, camera_away_yaw, rim_exclusions, wrist_yaw


def test_parallel_pinch_only_when_rotation_needs_room():
    yaw = torch.deg2rad(torch.tensor([-120., -120., -120.]))
    hand = torch.deg2rad(torch.tensor([210., 210., 210.]))
    joint = torch.tensor([-1.90, 0., -1.90])
    turn = torch.deg2rad(torch.tensor([35., 35., 35.]))
    limits = torch.tensor([[-2.897, 2.897], [-2.897, 2.897], [-2.897, .5]])
    result = wrist_yaw(yaw, hand, joint, turn, limits)
    torch.testing.assert_close(torch.rad2deg(result), torch.tensor([60., -120., -120.]))


def test_parallel_pinch_reserves_cross_table_place_headroom():
    # Mirrors seed43 orange_0 -> slot/orange/3: static place margin ~0.41 rad is
    # exhausted by cross-table base azimuth drift unless flipped to the parallel pinch.
    yaw = torch.tensor([0.0])
    hand = torch.tensor([0.0])
    joint = torch.tensor([-1.76])
    turn = torch.tensor([0.73])
    limits = torch.tensor([[-2.897, 2.897]])
    result = wrist_yaw(yaw, hand, joint, turn, limits)
    torch.testing.assert_close(result, torch.tensor([torch.pi]))


def test_base_camera_exclusions_prevents_wrist_camera_into_robot_column():
    # Mirrors opt4 white_3 -> slot/white/0 (cur_yaw=-90.6 deg, cur_wrist=-2.154):
    # k=3 (45 deg) can only reach place with sin(place_yaw)=-0.98 (camera into base),
    # whereas k=18 (270 deg) unwinds J7 to +0.98 with sin(place_yaw)=+0.82.
    angles = torch.arange(24) * (math.pi / 12)
    handle = torch.tensor([math.radians(55.0)])
    cur_yaw = torch.tensor([math.radians(-90.6)])
    cur_wrist = torch.tensor([-2.154])
    limits = torch.tensor([[-2.8973, 2.8973]])
    skipped = torch.zeros((1, 24), dtype=torch.bool)
    skipped = rim_exclusions(angles, handle, skipped)
    filtered = base_camera_exclusions(angles, handle, cur_yaw, cur_wrist, limits, skipped)
    assert bool(filtered[0, 3])
    assert not bool(filtered[0, 0])
    assert not bool(filtered[0, 18])
    # camera_away_yaw flips a camera-into-base parallel yaw to +Y when J7 allows.
    yaw = torch.tensor([math.radians(-90.0)])
    turn = torch.tensor([math.radians(35.0)])
    flipped = camera_away_yaw(yaw, torch.tensor([0.0]), torch.tensor([0.0]), turn, limits)
    assert math.sin(float(flipped[0] + turn[0])) > 0.15


def test_release_margin_keeps_handle_and_wrist_exclusions():
    from color16.expert import base_release_margin
    angles = torch.deg2rad(torch.tensor([0., 15., 30., 45., 60.]))
    handle = torch.deg2rad(torch.tensor([55.,55.]))
    skipped = torch.zeros(2,5,dtype=torch.bool)
    skipped[0,1] = True
    skipped[1,1:3] = True
    result = base_release_margin(angles,handle,skipped)
    assert result[0].tolist()==[True,True,False,True,True]
    assert torch.equal(result[1],skipped[1])


def test_base_diagonal_preserves_camera_exclusions():
    from color16.expert import base_release_margin
    angles = torch.deg2rad(torch.tensor([30., 240., 255., 270.]))
    skip = torch.zeros(1,4,dtype=torch.bool)
    handle = torch.deg2rad(torch.tensor([55.]))
    assert base_release_margin(angles,handle,skip).tolist()==[[True,False,True,True]]
    skip[0,1]=True
    assert base_release_margin(angles,handle,skip).tolist()==[[False,True,True,False]]
