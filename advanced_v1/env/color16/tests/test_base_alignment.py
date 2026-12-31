import torch
from color16.base_alignment import align_step


def test_alignment():
    delta = torch.tensor([[0., 0., z, 1., 2., 3.] for z in [-0.014, -0.014, 0.01]])
    xy = torch.tensor([[0.03, 0.04], [0.002, 0.], [0.02, 0.]])
    out = align_step(delta, xy)
    torch.testing.assert_close(out[:, 2], torch.tensor([0., -0.007, 0.01]))
    torch.testing.assert_close(out[:, 3:], delta[:, 3:])
    torch.testing.assert_close(out[:, 0], torch.tensor([0.0078, 0.0013, 0.013]))
