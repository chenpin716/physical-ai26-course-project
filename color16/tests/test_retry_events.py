import torch
import pytest
from color16.motion_probe import retry_events


def test_two_attempts_same_item():
    frames = torch.tensor([[0,0,0,1],[1,1,1,5],[0,1,1,3],[1,1,1,3]])
    assert retry_events(frames, ['black_0','orange_3'], True) == [
        dict(step=1, uid="orange_3", phase=1, grasp_choice=5),
        dict(step=3, uid="orange_3", phase=1, grasp_choice=3),
    ]
    assert retry_events(frames[:1], ['black_0'], False) == []
    with pytest.raises(ValueError):
        retry_events(frames, ['black_0','orange_3'], False)
