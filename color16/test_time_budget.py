from itertools import product
from types import SimpleNamespace

import pytest

from color16.time_budget import configure_probe, episode_seconds, step_limit


def test_all_layouts_same_size_same_limit():
    expected = [90] * 8 + [105, 120, 135, 135, 150, 165, 180, 180]
    for counts in product(range(5), repeat=4):
        if sum(counts):
            cfg = SimpleNamespace(episode_length_s=90)
            configure_probe(cfg, counts)
            assert cfg.episode_length_s == expected[sum(counts) - 1]
            env = SimpleNamespace(cfg=cfg, max_episode_length=cfg.episode_length_s * 30)
            assert step_limit(env, counts, 12000) == expected[sum(counts) - 1] * 30


def test_no_silent_shorter_limit():
    env = SimpleNamespace(
        cfg=SimpleNamespace(color_counts=(4, 4, 4, 4)), max_episode_length=2700
    )
    with pytest.raises(ValueError, match="horizon"):
        step_limit(env, (4, 4, 4, 4), 12000)
    env.max_episode_length = 5400
    with pytest.raises(ValueError, match="cap"):
        step_limit(env, (4, 4, 4, 4), 2700)


@pytest.mark.parametrize(
    "counts", [(0, 0, 0, 0), (5, 0, 0, 0), (1, 2, 3), (-1, 1, 2, 3), (True, 1, 1, 1)]
)
def test_invalid(counts):
    with pytest.raises(ValueError):
        episode_seconds(counts)


def test_timeout_does_not_export_reset_scene(monkeypatch, tmp_path):
    import json
    import torch
    from color16 import motion_probe
    from PIL import Image

    counts = (4, 4, 4, 4)
    cfg = SimpleNamespace()
    configure_probe(cfg, counts)
    obs = {
        "policy": {
            camera: torch.zeros((1, 2, 2, 3), dtype=torch.uint8)
            for camera in ("front", "wrist")
        }
    }
    env = SimpleNamespace(
        cfg=cfg,
        step_dt=1 / 30,
        max_episode_length=5400,
        color_layouts=[SimpleNamespace(poses=lambda: {})],
        reset=lambda: (obs, None),
    )
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    env.scene = {"white_0": SimpleNamespace(data=SimpleNamespace(root_quat_w=quat))}
    counter = 0

    def step(action):
        nonlocal counter
        counter += 1
        if counter == 5400:
            quat[0, 1] = 0.5  # different pose belongs to the next scene
        return obs, None, torch.tensor(False), torch.tensor(counter == 5400), None

    env.step = step
    cue = SimpleNamespace(uid="black_3", target="black_3", text="Pick the bowl.")
    transfer = SimpleNamespace(cue=lambda phase: cue)
    expert = SimpleNamespace(
        MAX_STEPS=12000,
        setup=lambda env: None,
        reset=lambda: None,
        plans=[[transfer]],
        targets=[["black_3", "white_0"]],
        index=[0],
        phase=[0],
        get_action=lambda env: torch.zeros(1, 8),
        advance=lambda: None,
        is_episode_done=False,
    )
    monkeypatch.setattr(motion_probe, "poses", lambda expert: {})
    monkeypatch.setattr(Image.Image, "save", lambda *args: None)
    args = SimpleNamespace(counts=counts, seed=42, output=tmp_path)
    with pytest.raises(RuntimeError, match="env reset at step 5400"):
        motion_probe.probe(env, args, expert)
    failure = json.loads((tmp_path / "interrupted.json").read_text())
    assert failure["timeout"] and failure["steps"] == 5400
    assert not (tmp_path / "diagnostic.json").exists()
    cups = json.loads((tmp_path / "cup_tilt.json").read_text())
    assert cups["valid_actions"] == 5399
    assert cups["cups"]["white_0"]["excursions"] == []
