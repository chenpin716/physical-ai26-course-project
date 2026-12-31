import cv2
import pytest

from color16.source_tracker import ColorCalibration, SourceTracker
from color16.test_segment import RGB, synthetic_scene


def scene(swatches=RGB):
    rgb, roi, _ = synthetic_scene()
    tracker = SourceTracker(roi, min_area_px=80, max_area_px=2800,
                            calibration=ColorCalibration(swatches))
    blank = rgb.copy()
    cv2.ellipse(rgb, (35, 36), (14, 8), 0, 0, 360, RGB["black"], -1)
    cv2.rectangle(rgb, (86, 22), (103, 49), RGB["orange"], -1)
    return tracker, blank, rgb


def test_revealed_layer_gets_new_identity_after_confirmed_pick():
    tracker, blank, rgb = scene()
    initial = tracker.update(rgb)
    assert {o.color for o in initial.values()} == {"black", "orange"}
    bowl = next(k for k, o in initial.items() if o.color == "black")
    assert tracker.update(blank) == {}
    assert tracker.update(rgb).keys() == initial.keys()
    tracker.update(blank)
    tracker.confirm_pick(bowl)
    with pytest.raises(ValueError):
        tracker.confirm_pick(bowl)
    revealed = tracker.update(rgb)
    assert bowl not in revealed
    assert len(revealed) == 2 and revealed.keys() & initial.keys() == initial.keys() - {bowl}


@pytest.mark.parametrize("refs", [{"black": RGB["black"]}, {**RGB, "gray": RGB["black"]}])
def test_missing_or_ambiguous_pair_fails_closed(refs):
    tracker, _, rgb = scene(refs)
    assert [o.color for o in tracker.update(rgb).values()] == (["orange"] if "orange" in refs else [])


def test_expired_uid_cannot_confirm_pick():
    tracker, blank, rgb = scene()
    uid = next(iter(tracker.update(rgb)))
    for _ in range(3):
        tracker.update(blank)
    with pytest.raises(ValueError):
        tracker.confirm_pick(uid)
