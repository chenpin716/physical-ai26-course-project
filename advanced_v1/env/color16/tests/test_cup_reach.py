from types import SimpleNamespace
import torch
from color16.cup_reach import bounded_step, reach


def test_saturated_elbow():
    jac = torch.eye(6, 7).repeat(2, 1, 1)
    jac[:, 2, 2] = .1
    jac[:, 2, 3] = .4
    jac[:, 3, 3] = 1.
    jac[:, 3, 6] = 1.
    goal = torch.zeros(2, 6)
    goal[:, 2] = -.006
    lo = torch.full((2, 7), -.22)
    lo[0, 3] = 0
    hi = torch.full_like(lo, .22)
    step = bounded_step(jac, goal, lo, hi)
    assert step[0, 3] == 0 and step[1, 3] < 0
    assert torch.all((lo <= step) & (step <= hi))
    assert torch.allclose((jac @ step.unsqueeze(-1))[:, 2, 0], goal[:, 2], atol=.0001)


def test_reach_stays_active_through_cup_release_zone():
    jac = torch.eye(6, 7).repeat(2, 1, 1)
    jac[:, 2, 2] = .15
    jac[:, 2, 3] = .40
    q = torch.zeros(2, 7)
    q[:, 3] = -3.06
    limits = torch.stack((torch.full((2, 7), -3.5), torch.full((2, 7), 3.5)), dim=-1)
    limits[:, 3, 0] = -3.0718
    robot = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=q,
            body_link_pose_w=torch.zeros(2, 2, 7),
        ),
        root_physx_view=SimpleNamespace(
            get_jacobians=lambda: jac.unsqueeze(1).repeat(1, 2, 1, 1),
        ),
    )
    env = SimpleNamespace(scene={"robot": robot})
    expert = SimpleNamespace(
        order=torch.zeros((2, 1), dtype=torch.long),
        _row=torch.arange(2),
        index=torch.zeros(2, dtype=torch.long),
        _arm_ids=list(range(7)),
        _limits=limits,
        phase=torch.tensor([5, 5]),
        _cup=torch.tensor([True]),
        env_done=torch.tensor([False, False]),
        _retract=torch.tensor([False, False]),
        debug_place_terms=torch.tensor([[0.006, 0.0, 0.0, 0.0], [0.002, 0.0, 0.0, 0.0]]),
        debug_release_error=torch.tensor([[-0.005, -0.005, -0.006], [-0.005, -0.005, -0.002]]),
        _jac_id=0,
        _hand_id=0,
        _positions=lambda: torch.zeros(2, 1, 3),
    )
    action = torch.cat((q.clone(), torch.zeros(2, 1)), dim=1)
    out = reach(expert, env, action)
    # Row 0 (above_floor=6mm, saturated J4) should actively descend using remaining joints
    assert not torch.allclose(out[0, :7], action[0, :7])
    # Row 1 (above_floor=2mm, already below release threshold) should leave action untouched
    assert torch.allclose(out[1, :7], action[1, :7])
