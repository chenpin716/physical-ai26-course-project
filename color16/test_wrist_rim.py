from types import SimpleNamespace as NS

import numpy as np
import pytest

from color16.layout import L
from color16.safety_control import RimServo
from color16.wrist_rim import WristRimDepth, _rotation


def scene(level=3):
    z = L.TABLE_Z + .050 + .0325*level
    xyz = (7., 3., z+.24)
    target = NS(uid="a", est_x=7., est_y=3.04, est_level=level, kind="bowl")
    y, x = np.indices((480, 640))
    scale = 640*24/38.11/.24
    r = np.hypot(x-320, y-(240+.04*scale))/scale
    rgb = np.repeat(np.where(r < .060, 45, 210)[:, :, None], 3, axis=2).astype(np.uint8)
    return target, xyz, rgb


@pytest.mark.parametrize("level", [2, 3])
def test_visible_rim_refines_only_depth_of_selected_bowl(level):
    target, xyz, rgb = scene(level)
    old = rgb.copy()
    fit = WristRimDepth()
    for age in (8, 10):
        assert fit.observe(target, age, rgb, xyz, [0., 1., 0., 0.]) is None
        assert fit.offset is None
    detail = fit.observe(target, 12, rgb, xyz, [0., 1., 0., 0.])
    assert detail["accepted"] and abs(detail["depth_shift_mm"]+40) <= 6
    assert target.est_y == 3.04
    np.testing.assert_array_equal(old, rgb)
    assert fit.observe(target, 0, rgb, xyz, [0., 1., 0., 0.]) is None
    assert fit.offset is None


@pytest.mark.parametrize("case", ["empty", "late", "gap", "cup", "low", "changed", "missing", "crop"])
def test_no_stale_or_unverified_depth(case):
    target, xyz, rgb = scene()
    fit = WristRimDepth()
    ages = {"gap": [8, 10, 22], "late": [42, 44, 46]}.get(case, [8, 10, 12])
    if case == "cup":
        target.kind = "cup"
    if case == "low":
        target.est_level = 1
    if case == "empty":
        rgb.fill(0)
    if case == "crop":
        rgb = rgb[:320]
    if case == "missing":
        rgb = None
    for age in ages:
        if case == "changed" and age == 12:
            target = NS(**vars(target))
        assert fit.observe(target, age, rgb, xyz, [0., 1., 0., 0.]) is None
    assert fit.offset is None


def test_subthreshold_shift_is_ignored():
    target, xyz, rgb = scene()
    target.est_y = 3.003
    fit = WristRimDepth()
    for age in (8, 10, 12):
        detail = fit.observe(target, age, rgb, xyz, [0., 1., 0., 0.])
    assert not detail["accepted"]
    np.testing.assert_array_equal(fit.offset, np.zeros(2))


def test_offset_preserves_command_guards():
    target, _, _ = scene()
    xyz = (7., 3.097, L.TABLE_Z+.26)
    cmd = np.zeros(8)
    cmd[-1] = 1.
    args = (target, xyz, [0., 1., 0., 0.], np.eye(6, 7), np.zeros(7), cmd, .056, np.tile([-1., 1.], (7, 1)))
    np.testing.assert_array_equal(RimServo().correct(*args)[0], cmd)
    delta = np.array([0., -.040])
    result, event = RimServo().correct(*args, rim_offset=delta)
    assert 0 < event["correction_mm"] <= 6 and -.00601 <= result[1] < 0
    np.testing.assert_array_equal(result[2:], cmd[2:])
    cmd[-1] = -1.
    np.testing.assert_array_equal(RimServo().correct(*args, rim_offset=delta)[0], cmd)
    np.testing.assert_allclose(_rotation([0., 1., 0., 0.]), np.diag([1., -1., -1.]))
