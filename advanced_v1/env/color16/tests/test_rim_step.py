from types import SimpleNamespace as NS

import numpy as np
import pytest

from color16.layout import L
from color16.safety_control import RimServo


def apply(case, enabled):
    target = NS(uid="a", kind="bowl", est_level=3, est_x=7., est_y=2.96)
    cmd = np.zeros(8, dtype=np.float32)
    cmd[7] = -1. if case == "closing" else 1.
    cmd[0] = .009 if case != "helpful" else -.022
    cmd[2] = .038 if case == "transit" else -.003
    if case == "large":
        cmd[0] = .060
    offset = None if case == "unverified" else np.array([0., -.04])
    if case == "low":
        target.est_level = 1
    width = .01 if case == "closed" else .056
    xyz = (7. if case == "centered" else 7.035, 2.977, L.TABLE_Z+.137+target.est_level*L.BOWL_STACK_STEP+.04)
    if case == "centered":
        cmd[0] = .016
    limits = np.tile([-1., 1.], (7, 1))
    if case == "limit":
        limits[0, 0] = -.001
    jac = np.eye(6, 7)
    if case == "singular":
        jac[:] = 0.
    before = cmd.copy()
    result, info = RimServo().correct(target, xyz, [0., 1., 0., 0.], jac, np.zeros(7), cmd, width, limits,
                                      rim_offset=offset, project_step=enabled)
    np.testing.assert_array_equal(cmd, before)
    np.testing.assert_array_equal(result[2:], before[2:])
    return result, info


def test_net_step_reverses_outward_absolute_command():
    old, _ = apply("outward", False)
    new, info = apply("outward", True)
    assert old[0] > 0 and -.0061 < new[0] < -.004
    assert info["projected_error_mm"] < info["error_mm"] < info["proposed_error_mm"]
    assert info["projected_step_mm"] <= 6.1


def test_lateral_drift_stopped_at_center():
    new, info = apply("centered", True)
    assert abs(new[0]) < .0001
    assert info["projected_error_mm"] < .1


@pytest.mark.parametrize("case", ["transit", "helpful", "unverified", "low", "closed", "closing"])
def test_unrelated_or_helpful_step_retains_original_path(case):
    old, detail = apply(case, False)
    new, info = apply(case, True)
    np.testing.assert_array_equal(new, old)
    assert info == detail


@pytest.mark.parametrize("case", ["singular", "limit", "large"])
def test_invalid_projection_preserves_policy(case):
    out, info = apply(case, True)
    assert info is None and out[0] == pytest.approx(.060 if case == "large" else .009)
