import torch

from color16 import base_alignment, cup_reach
from color16.test_expert import fake_env, kernel


def single_env():
    env = fake_env()
    env.num_envs = 1
    env.color_layouts = env.color_layouts[:1]
    env.scene.env_origins = env.scene.env_origins[:1]
    for item in env.scene.values():
        for key, value in vars(item.data).items():
            setattr(item.data, key, value[:1])
    env.scene["robot"].root_physx_view.get_jacobians = lambda: torch.eye(6, 9).expand(1, 1, 6, 9)
    return env


def test_single_lane_solvers_only_run_on_matching_release(monkeypatch):
    env = single_env()
    expert = kernel(monkeypatch)()
    expert.setup(env)
    expert.reset("fixed")
    expert.align_bases = expert.cup_reach = True
    calls = []
    def record(name):
        def apply(expert, env, action):
            calls.append(name)
            return action
        return apply
    monkeypatch.setattr(base_alignment, "correct", record("Place the bowl."))
    monkeypatch.setattr(cup_reach, "reach", record("Place the cup."))
    kinds = {t.place.text: i for i, t in enumerate(expert.plans[0])}
    assert len(kinds) == 3
    for text, index in kinds.items():
        expert.index.fill_(index)
        for phase in range(8):
            calls.clear()
            expert.phase.fill_(phase)
            expert.get_action(env)
            assert calls == ([text] if phase == 5 and text != "Stack the bowl." else [])
