from types import SimpleNamespace

import numpy as np
import pytest

from color16.closed_loop import OnlineRGBController
from color16.test_closed_loop import _disk_mask
from color16.tilted_rim import tilted_gray


def scene(slope=.25, bottom=308):
    image = np.full((480, 640, 3), (185, 160, 130), np.uint8)
    y, x = np.indices(image.shape[:2])
    image[(abs(x-230) < 30) & (y >= 258+slope*(x-230)) & (y < bottom)] = 128
    return image


@pytest.mark.parametrize("slope", [-.25, .25])
def test_tilt_requires_current_pixels_and_source(slope):
    im = scene(slope)
    anchors = [(226., 252.)]
    candidate, = tilted_gray(im, anchors)
    assert candidate.color == "gray" and candidate.mask.sum() >= 440
    assert np.all(im[candidate.mask] == 128)
    for invalid in [scene(0.), scene(slope, 287), np.zeros_like(im)]:
        assert not list(tilted_gray(invalid, anchors))
    assert not list(tilted_gray(im, [(290., 252.)]))
    assert not list(tilted_gray(im, []))


@pytest.mark.parametrize("prior,enabled,under,expected", [
    (True, True, 285, "gray"), (True, True, None, "gray"), (True, True, 255, "black"),
    (False, True, 285, "black"), (True, False, 285, "black"),
])
def test_visible_top_before_lower_bowl(prior, enabled, under, expected):
    obs = [] if not under else [SimpleNamespace(color="black", mask=_disk_mask(229, under))]
    ctrl = OnlineRGBController(SimpleNamespace(candidates=lambda _: obs), mask_enabled=False, tilted_rim=enabled)
    if prior:
        ctrl._gray_sites.append((226., 252.))
    assert ctrl._acquire_pick(scene(), 0, 1.2, .08)
    assert ctrl.active.color == expected and len(ctrl.last_targets) == 1
    assert not ctrl.placed and not ctrl.done
    ctrl.reset()
    assert not ctrl._gray_sites
