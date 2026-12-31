from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from color16.release_trace import ReleaseTrace


def fixture():
    robot = NS(
        data=NS(body_link_pose_w=torch.zeros(1, 2, 7), joint_pos=torch.zeros(1, 3)),
        find_bodies=lambda name: ([1], [name]),
        find_joints=lambda names, preserve_order: ([2, 1], names),
    )
    robot.data.body_link_pose_w[0, 1, 3] = 1
    objects = {
        name: NS(data=NS(root_pos_w=torch.zeros(1, 3), root_quat_w=torch.tensor([[1., 0, 0, 0]])))
        for name in ("gray_0", "black_0")
    }
    env = NS(scene={"robot": robot, **objects})
    return ReleaseTrace(env, ["black_0", "gray_0"], 2), env


@pytest.mark.parametrize("reset", [True, False])
def test_frame_alignment(tmp_path, reset):
    trace, env = fixture()
    trace.before_action(0, 5)
    env.scene["gray_0"].data.root_pos_w[0, 0] = 0.01
    env.scene["robot"].data.joint_pos[0] = torch.tensor([0., 0.02, 0.03])
    trace.before_action(0, 6)
    env.scene["gray_0"].data.root_pos_w[0, 0] = float("nan") if reset else 0.04
    trace.save(tmp_path, reset=reset)
    with np.load(tmp_path / "release_trace.npz") as data:
        assert bool(data["reset"]) == reset
        assert list(data["order"]) == ["black_0", "gray_0"]
        assert data["actions"].tolist() == [[0, 5], [0, 6]][:2 - reset]
        assert data["objects_xyz_wxyz"].shape == (3 - reset, 2, 7)
        np.testing.assert_allclose(data["objects_xyz_wxyz"][:, 1, 0], [0, 0.01, 0.04][:3 - reset])
        np.testing.assert_allclose(data["finger_joints_m"][1], [0.03, 0.02])
        np.testing.assert_allclose(data["hand_xyz_wxyz"][:, 3], 1)


def test_nonfinite_is_not_written(tmp_path):
    trace, env = fixture()
    trace.before_action(0, 6)
    env.scene["robot"].data.joint_pos[0, 1] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        trace.save(tmp_path)
    assert not (tmp_path / "release_trace.npz").exists()
