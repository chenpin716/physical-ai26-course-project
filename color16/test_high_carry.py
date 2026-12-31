from types import SimpleNamespace as NS

import pytest
import torch
from color16.expert import build_expert


def test_carry_latches_and_restores_height():
    class Kernel:
        def get_action(self, env):
            return motion._TRANSFER_HEIGHT

    motion = NS(__name__="_color16_motion", _PHASE_TIMEOUTS=(60,),
                TablewareSortingMultiStateMachine=Kernel, _TRANSFER_HEIGHT=1.009)
    e = build_expert(motion)()
    env = NS(scene=NS(env_origins=torch.zeros(1,3)))
    e.plans = [[]]
    e.high_carry = True
    e.phase = torch.tensor([4])
    e.phase_steps = e.index = e._row = torch.tensor([0])
    e.order = torch.tensor([[0]])
    e._bowl = torch.tensor([True])
    e._positions = lambda: torch.tensor([[[7.428,2.918,.858]]])
    e.slots = torch.tensor([[[6.632,2.685]]])
    e.saved_pos = torch.tensor([[[7.274,2.774,.715]]])
    e.finished_cups = torch.tensor([[True]])
    assert e.get_action(env) == pytest.approx(1.077)
    assert motion._TRANSFER_HEIGHT == 1.009
    e.phase_steps = torch.tensor([1])
    e.finished_cups.fill_(False)
    assert e.get_action(env) == pytest.approx(1.077)
    e.phase.fill_(5)
    assert e.get_action(env) == 1.009
    e.phase.fill_(4)
    e.phase_steps.zero_()
    assert e.get_action(env) == 1.009
