"""CPU integration with actual motion and quaternion code, synthetic scene and Jacobian."""

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from color16.demonstration import ASSETS
from color16.expert import build_expert
from color16.layout import L, SLOTS, sample


def isolated(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def kernel(monkeypatch):
    root = next(
        p for p in Path(L.__file__).parents if (p / "packages/simulator").is_dir()
    )
    sim = root / "packages/simulator/src/simulator"
    with monkeypatch.context() as m:

        def inject(name, value):
            m.setitem(sys.modules, name, value)

        inject(
            "isaaclab.utils.math",
            isolated(
                "_color_math",
                root / "dependencies/IsaacLab/source/isaaclab/isaaclab/utils/math.py",
            ),
        )
        inject("leisaac.datagen.state_machine.base", NS(StateMachineBase=object))
        inject("simulator", NS(FRANKA_JOINT_NAMES=list(range(9))))
        inject(
            "simulator.tasks.tableware_sorting.tableware_sorting_env_cfg",
            NS(
                BASKET_RIM_Z=L.TABLE_Z + 0.05,
                TABLE_Z=L.TABLE_Z,
                TABLEWARE_GRIPPER_OPEN=0.028,
                OBJECT_BOUNDS={
                    "bowl_1": (0.062, (0.0, 0.0), 0.0),
                    "white_cup": (0.036, (0.0, 0.0), 0.0),
                },
                ROBOT_POSITION=(7.0, 2.4, 0.6),
                CUP_HANDLE_YAW=math.radians(55),
                CUTLERY_HANDLE_GRASPS={},
                _UTENSIL_COLLIDERS={},
            ),
        )
        pkg = "simulator.tasks.tableware_sorting_multi."
        inject(pkg + "layout", L)
        inject(pkg + "scoring", NS(score=None))
        inject(pkg + "tableware_sorting_multi_env_cfg", NS(ALL_INSTANCES=()))
        module = isolated(
            "_color16_motion", sim / "datagen/state_machine/tableware_sorting_multi.py"
        )
    return build_expert(module)


class Scene(dict):
    pass


def fake_env():
    layouts = [sample(4, 4, 4, 4), sample(0, 0, 0, 1)]
    scene = Scene()
    scene.env_origins = torch.tensor([[0.0, 0.0, 0.0], [15.0, 0.0, 0.0]])
    for uid in ASSETS:
        pos = torch.tensor(
            [s.poses().get(uid, (8.7, 2.5, 0.008, 0.0))[:3] for s in layouts]
        )
        scene[uid] = NS(
            data=NS(
                root_pos_w=pos + scene.env_origins,
                root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2),
                root_lin_vel_w=torch.zeros(2, 3),
            )
        )
    data = NS(
        default_joint_pos=torch.zeros(2, 9),
        joint_pos=torch.zeros(2, 9),
        soft_joint_pos_limits=torch.tensor([[[-3.0, 3.0]] * 9] * 2),
        body_link_pose_w=torch.tensor([[[7.0, 2.7, 1.0, 1.0, 0.0, 0.0, 0.0]] * 2] * 2),
    )
    data.body_link_pose_w[:, :, :3] += scene.env_origins[:, None]
    scene["robot"] = NS(
        data=data,
        find_bodies=lambda _: ([1], None),
        find_joints=lambda ids, **kw: (ids, None),
        root_physx_view=NS(get_jacobians=lambda: torch.eye(6, 9).expand(2, 1, 6, 9)),
    )
    return NS(
        device="cpu", num_envs=2, scene=scene, color_layouts=layouts, step_dt=1 / 30
    )


def test_motion_tables_and_steps(monkeypatch):
    expert = kernel(monkeypatch)()
    env = fake_env()
    expert.setup(env)
    expert.reset("fixed")
    assert expert.env is env and not hasattr(env, "multi_layouts")
    assert expert.count.tolist() == [16, 1] and expert.visible.sum(1).tolist() == [
        16,
        1,
    ]
    assert expert._release_bottom.shape == (2, 16)
    assert expert._basket_half_xy.shape == (2, 2)
    for i, transfer in enumerate(expert.plans[0]):
        assert expert.slots[0, i].tolist() == pytest.approx(SLOTS[transfer.place.slot])
        assert expert.support[0, i] == transfer.support
        assert expert.fine_text(0, i, 2) == transfer.place.text
        assert ASSETS[expert.order[0, i]] == transfer.pick.uid
    for phase in range(8):
        expert.phase.fill_(phase)
        action = expert.get_action(env)
        assert action.shape == (2, 8) and torch.isfinite(action).all()
    expert._advance_phase.fill_(True)
    expert._abort.fill_(False)
    expert._retry.fill_(False)
    expert.advance()
    assert expert.env_done.tolist() == [False, True]
    env.scene["white_0"].data.root_pos_w[1, 0] += 0.012
    expert._advance_phase.fill_(False)
    expert.advance()
    assert expert.drift[1].item() == pytest.approx(0.012, abs=2e-6)
    with pytest.raises(RuntimeError, match="no official score"):
        expert.success_mask(env)


def test_observed_stability(monkeypatch):
    from color16.motion_probe import stability

    expert = kernel(monkeypatch)()
    env = fake_env()
    expert.setup(env)
    expert.reset("fixed")
    env.scene["white_0"].data.root_lin_vel_w[0, :2] = torch.tensor([0.03, 0.04])
    env.scene["gray_0"].data.root_quat_w[0] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    values = stability(expert)
    assert len(values) == 16
    assert values["white_0"]["speed_m_s"] == pytest.approx(0.05)
    assert values["gray_0"]["up"] == -1
    assert values["black_1"]["up"] == 1


def test_center_bases_only_affects_first_bowl_per_colour(monkeypatch):
    env = fake_env()
    expert = kernel(monkeypatch)()
    expert.center_bases = True
    original = SLOTS.copy()
    expert.setup(env)
    expert.reset("fixed")
    changed = []
    for lane, transfers in enumerate(expert.plans):
        for i, t in enumerate(transfers):
            x, y = original[t.place.slot]
            offset = 0.004 if t.place.text == "Place the bowl." else 0.0
            assert expert.slots[lane, i].tolist() == pytest.approx((x, y + offset))
            if offset:
                changed.append(t.place.slot)
    assert sorted(changed) == ["slot/black/0", "slot/gray/0"]
    assert original == SLOTS
