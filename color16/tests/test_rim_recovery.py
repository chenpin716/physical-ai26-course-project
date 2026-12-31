import pytest

from color16.closed_loop import Cue
from color16.test_closed_loop import _timeout_fixture
from color16.wrist_rim import RimRecovery


def test_recovery_requires_recent_alignment_and_contiguous_divergence():
    guard, target = RimRecovery(), object()
    for step, error in enumerate([55, 50, 44, 18, 39, 36, 25, 35, 45, 50]):
        guard.observe(target, step, error)
        assert not guard.lost(target, step + 1)
    guard.observe(target, 11, 48)
    guard.observe(target, 12, 49)
    assert not guard.lost(target, 13)
    guard.observe(target, 13, 52)
    assert guard.lost(target, 14)
    assert not guard.lost(target, 15)
    assert not guard.lost(object(), 14)
    for step in range(29, 33):
        guard.observe(target, step, 50)
    assert not guard.lost(target, 33)
    guard.observe(target, 33, 10)
    other = object()
    for step in range(34, 37):
        guard.observe(other, step, 50)
    assert not guard.lost(other, 37)


@pytest.mark.parametrize("level,age,z,width,lost,abort", [
    (3, 78, 1.014, .078, True, True),
    (2, 78, .970, .078, True, True),
    (3, 78, 1.014, .078, False, False),
    (3, 78, 1.014, .030, True, False),
    (3, 78, .964, .078, True, False),
    (3, 37, 1.014, .078, True, False),
    (1, 78, 1.014, .078, True, False),
    (0, 78, 1.014, .078, True, False),
])
def test_early_retreat_only_above_open_tall_bowl(level, age, z, width, lost, abort):
    ctrl, rgb = _timeout_fixture()
    ctrl.held = False
    if level:
        ctrl.active.color, ctrl.active.kind, ctrl.active.est_level = "gray", "bowl", level
        ctrl._locked_slot = "slot/gray/0"
        ctrl.active_cue = Cue("Pick the bowl.", "o", "o", ctrl._locked_slot, 0)
    ctrl._stage_steps = age
    _, task, switched = ctrl.step(age, rgb, (7., 3., z), width, lost_alignment=lost)
    if abort:
        assert switched and not task and ctrl.active is None and not ctrl.done
        assert ctrl.action_mode == "recover_empty" and ctrl.recoveries == 1
        assert ctrl.last_event["recovery_reason"] == "pick_alignment_lost"
        assert not ctrl.last_event["committed"]
    else:
        assert ctrl.active is not None and ctrl.recoveries == 0
