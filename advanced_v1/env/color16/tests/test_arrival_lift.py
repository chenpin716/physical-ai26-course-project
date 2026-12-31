from types import SimpleNamespace as NS

import numpy as np
import pytest

from color16.closed_loop import OnlineRGBController
from color16.test_closed_loop import _disk_mask


def setup_scene(continuous=True):
    seen = []
    ctrl = OnlineRGBController(NS(candidates=lambda _: seen), verify_grip=True,
                               mask_enabled=False, continuous=continuous, lift_check=True)
    front = np.full((480, 640, 3), 165, np.uint8)
    return ctrl, seen, front, (7., 3., 1.21)


def test_continuous_wait_and_replan():
    ctrl, seen, f, high = setup_scene()
    for i in range(17):
        ctrl.step(i, f, high, .056)
    assert not ctrl.done and [e["event"] for e in ctrl.events] == ["waiting_for_arrival"]
    seen.append(NS(color="orange", mask=_disk_mask(396, 274)))
    assert ctrl.step(17, f, high, .056)[1] == "Pick the cup."
    track = ctrl.active.track_id
    seen.append(NS(color="white", mask=_disk_mask(430, 274)))
    for i in range(18, 29):
        assert ctrl.step(i, f, high, .056)[1] == "Pick the cup."
    assert ctrl.step(29, f, high, .056)[1:] == ("", True)
    assert ctrl.action_mode == "recover_empty" and ctrl.active is None
    assert ctrl.tracks[track].total_fails == 0 and ctrl.last_event["event"] == "scene_changed"
    ctrl.notify_recovery_complete()
    ctrl.step(50, f, high, .056)
    assert len(ctrl.last_targets) == 2 and ctrl.action_mode == "policy"


@pytest.mark.parametrize("case", ["brief", "far", "low", "closing", "static", "known", "held"])
def test_no_interruption(case):
    ctrl, seen, f, high = setup_scene(case != "static")
    seen.append(NS(color="orange", mask=_disk_mask(396, 274)))
    obj = NS(color="white", mask=_disk_mask(150 if case == "far" else 430, 274))
    if case == "known":
        seen.append(obj)
    ctrl.step(0, f, high, .056)
    if case == "held":
        ctrl._enter_place(1, f)
    if case != "known":
        seen.append(obj)
    for i in range(1, 16):
        if i == 8 and case == "brief":
            seen.pop()
        xyz = (7., 3., ctrl.cfg.clear_view_z_m - .05) if case == "low" else high
        ctrl.step(i, f, xyz, .008 if case == "held" or (case == "closing" and i == 6) else .056)
    assert not any(e["event"] == "scene_changed" for e in ctrl.events)
    assert ctrl.active is not None


@pytest.mark.parametrize("case", ["lift", "old", "narrow", "missing", "brief", "no_jaw", "off"])
def test_two_view_lift(case):
    ctrl, seen, f, high = setup_scene(False)
    ctrl.lift_check = case != "off"
    seen.append(NS(color="orange", mask=_disk_mask(396, 274)))
    if case == "old":
        f[170:207, 408:464] = 34
    ctrl.step(0, f, high, .056)
    ctrl._stage_steps = 80
    if case == "missing":
        seen.clear()
    wrist = f.copy()
    wrist[245:390, 75:245] = 30
    if case != "no_jaw":
        wrist[285:355, 245:395] = 36
    for i in range(4):
        if case != "brief" or i >= 2:
            f[170:207, 408:464] = 34
        ctrl.step(81+i, f, high, .005 if case == "narrow" else .00745, wrist_rgb=wrist)
    assert ctrl.held
    assert ctrl.active.color == ("black" if case == "lift" else "orange")
    if case == "lift":
        assert not ctrl.active.mask.any() and ctrl.active_cue.slot == "slot/black/0"
