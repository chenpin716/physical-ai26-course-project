from types import SimpleNamespace as NS

import pytest

from color16.closed_loop import OnlineRGBController, project_point, unproject_to_z
from color16.layout import L
from color16.test_closed_loop import _order_target


def _table():
    stack, near, far = _order_target(0, 7.26, "bowl", 3), _order_target(1, 7.37), _order_target(2, 6.8)
    stack.u, stack.v = 193., 237.5
    stack.est_x, stack.est_y = unproject_to_z(stack.u, stack.v, L.TABLE_Z + .043 + 3*L.BOWL_STACK_STEP)
    near.u, near.v = 136., 273.5
    near.est_x, near.est_y = unproject_to_z(near.u, near.v, L.TABLE_Z + .075)
    far.u, far.v = project_point(far.est_x, far.est_y, L.TABLE_Z + .062)
    return stack, near, far


@pytest.mark.parametrize("tries,far_fails,index", [(1, 1, 0), (2, 1, 2), (2, 2, 1), (2, 0, 2)])
def test_stack_retry_with_clear_alternatives(tries, far_fails, index):
    ctrl = OnlineRGBController(NS(), risk_dp=True)
    ts = _table()
    ctrl.tracks["0"] = NS(total_fails=tries, consec_fails=tries)
    ctrl.tracks["2"] = NS(total_fails=far_fails, consec_fails=far_fails)
    chosen, _, reason = ctrl._select_next_target(ts)
    assert chosen is ts[index]
    if index == 2 and far_fails:
        assert reason == "retry_clear_before_blocked_cup"
    if tries == 2:
        assert ctrl._select_next_target(ts[:2])[0] is ts[1]
    assert ctrl._select_next_target(ts[1:2])[0] is ts[1]
    assert ctrl.tracks["0"].consec_fails == tries


def test_dp_only_calibrates_planning_geometry(monkeypatch):
    ctrl = OnlineRGBController(NS(), risk_dp=True)
    ts = _table()
    near = ts[1]
    before = near.est_x, near.est_y
    observed = []
    def cost(i, mask, scene):
        observed.append(next((o.x, o.y) for o in scene if o.name == near.uid))
        return 0.
    monkeypatch.setattr(ctrl._dp, "step_cost", cost)
    ctrl._select_next_target(ts)
    assert observed and all(p == unproject_to_z(near.u, near.v, L.TABLE_Z + .062) for p in observed)
    assert (near.est_x, near.est_y) == before and before != observed[0]
