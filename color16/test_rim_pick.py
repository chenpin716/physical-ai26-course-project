import torch
from color16.expert import rim_exclusions


def test_handle_rotation_and_skip_history():
    angles = torch.deg2rad(torch.tensor([15., 30., 90., 120.]))
    handle = torch.deg2rad(torch.tensor([55., 100., 55.]))
    skipped = torch.zeros(3, 4, dtype=torch.bool)
    skipped[0, 0] = True
    skipped[2, :2] = True
    masks = rim_exclusions(angles, handle, skipped)
    assert masks.tolist() == [[True, False, True, True],
                              [False, False, False, True],
                              [True, True, False, False]]
    assert skipped.sum() == 3
