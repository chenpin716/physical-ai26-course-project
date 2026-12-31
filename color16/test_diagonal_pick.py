from types import SimpleNamespace as NS
import torch
from color16.expert import build_expert


def test_edge_angles_only_and_preserve_history():
    class Kernel:
        def _select_grasp(self, *args):
            return self._skip_grasp.clone()

    e = build_expert(NS(__name__="_color16_motion", _PHASE_TIMEOUTS=(60,), TablewareSortingMultiStateMachine=Kernel))()
    e._row = torch.arange(3)
    e._cup = torch.tensor([True, False])
    e.env = NS(scene=NS(env_origins=torch.zeros(3, 3)))
    e._skip_grasp = torch.zeros(3, 24, dtype=torch.bool)
    e._skip_grasp[:, 7] = True
    args = (
        torch.tensor([0, 0, 1, 0]),
        torch.tensor([[[7.38], [7.38]], [[7.2], [7.2]], [[7.38], [7.38]], [[6.62], [6.62]]]),
        None,
    )
    e._row = torch.arange(4)
    e._skip_grasp = torch.zeros(4, 24, dtype=torch.bool)
    e._skip_grasp[:, 7] = True
    e.env = NS(scene=NS(env_origins=torch.zeros(4, 3)))
    old = e._select_grasp(*args)
    e.diagonal_pick = True
    changed = e._select_grasp(*args)
    assert torch.equal(old, e._skip_grasp)
    assert (changed ^ old).nonzero().tolist() == [[0, 1], [0, 2], [3, 1], [3, 2]]


def test_radial_outer_corner_cups_enable_diagonal_pick():
    class Kernel:
        def _select_grasp(self, *args):
            return self._skip_grasp.clone()

    e = build_expert(NS(__name__="_color16_motion", _PHASE_TIMEOUTS=(60,), TablewareSortingMultiStateMachine=Kernel))()
    e._row = torch.arange(2)
    e._cup = torch.tensor([True, True])
    e.env = NS(scene=NS(env_origins=torch.zeros(2, 3)))
    e._skip_grasp = torch.zeros(2, 24, dtype=torch.bool)
    e.diagonal_pick = True
    # (7.307, 2.967) is on the outer reach arc (r=0.645 > 0.625); (7.15, 2.92) is interior.
    centres = torch.tensor([[[7.307, 2.967], [7.15, 2.92]], [[7.307, 2.967], [7.15, 2.92]]])
    out = e._select_grasp(torch.tensor([0, 1]), centres, None)
    assert out.nonzero().tolist() == [[0, 1], [0, 2]]
