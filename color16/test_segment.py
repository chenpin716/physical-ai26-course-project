import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from color16.segment import RGBSegmenter
from color16.tracker import RGBTracker

SHAPE = (96, 170)
BACKGROUND = (205, 190, 156)
RGB = {
    "black": (48, 48, 48),
    "gray": (120, 119, 118),
    "orange": (221, 111, 25),
    "white": (240, 239, 233),
}

REFERENCE_SHAPE = (480, 640)
REFERENCE_ROI = ((198, 228), (385, 228), (395, 331), (188, 331))

# Manual RGB annotation for assessment only. The boundary is approximate.
MANUAL_BOWL = (
    (321, 283), (326, 278), (339, 274), (353, 272), (368, 274), (379, 278),
    (383, 284), (382, 294), (377, 303), (367, 309), (352, 311), (337, 309),
    (328, 305), (323, 296),
)
MANUAL_STACK = ((221, 240), (284, 240), (284, 309), (221, 309))


def polygon(shape, points):
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 1)
    return mask.astype(bool)


def synthetic_scene():
    roi = polygon(SHAPE, ((12, 12), (155, 12), (155, 84), (12, 84)))
    rgb = np.full((*SHAPE, 3), BACKGROUND, dtype=np.uint8)
    return rgb, roi, RGBSegmenter(roi, min_area_px=80, max_area_px=2800)


def test_extracts_four_colors_for_the_tracker():
    rgb, roi, segmenter = synthetic_scene()
    cv2.ellipse(rgb, (35, 36), (14, 8), 0, 0, 360, RGB["black"], -1)
    cv2.ellipse(rgb, (70, 62), (14, 8), 0, 0, 360, RGB["gray"], -1)
    cv2.rectangle(rgb, (86, 22), (103, 49), RGB["orange"], -1)
    cv2.rectangle(rgb, (118, 24), (135, 53), RGB["white"], -1)
    candidates = segmenter.segment(rgb)
    assert {c.color for c in candidates} == set(RGB)
    assert len(candidates) == 4
    assert all(c.mask.dtype == np.bool_ and c.mask.shape == SHAPE for c in candidates)
    assert all(not np.any(c.mask & ~roi) for c in candidates)
    visible = RGBTracker(SHAPE).update(candidates)
    assert {o.color for o in visible.values()} == set(RGB)


def test_substantial_same_color_cores_in_one_component_are_rejected():
    rgb, _, segmenter = synthetic_scene()
    for center in ((55, 48), (85, 48)):
        cv2.ellipse(rgb, center, (16, 10), 0, 0, 360, RGB["gray"], -1)
    assert segmenter.segment(rgb) == []


def test_touching_orange_and_white_are_withheld():
    rgb, _, segmenter = synthetic_scene()
    cv2.rectangle(rgb, (55, 32), (73, 61), RGB["orange"], -1)
    cv2.rectangle(rgb, (74, 32), (92, 61), RGB["white"], -1)
    assert segmenter.segment(rgb) == []


def test_color_between_neutral_bands_and_mixed_neutral_are_withheld():
    rgb, _, segmenter = synthetic_scene()
    cv2.ellipse(rgb, (42, 52), (14, 9), 0, 0, 360, (85, 85, 85), -1)
    rgb[46:59, 77:90] = RGB["black"]
    rgb[46:59, 90:103] = RGB["gray"]
    assert segmenter.segment(rgb) == []


def test_orange_yellow_boundary_is_withheld():
    rgb, _, segmenter = synthetic_scene()
    boundary = cv2.cvtColor(np.array([[[25, 180, 220]]], dtype=np.uint8), cv2.COLOR_HSV2RGB)
    rgb[30:60, 47:69] = boundary[0, 0]
    assert segmenter.segment(rgb) == []


def test_no_partial_or_out_of_roi_candidates():
    rgb, _, segmenter = synthetic_scene()
    cv2.rectangle(rgb, (3, 42), (11, 60), RGB["orange"], -1)
    cv2.rectangle(rgb, (9, 20), (28, 37), RGB["white"], -1)
    cv2.ellipse(rgb, (63, 51), (14, 9), 0, 0, 360, RGB["gray"], -1)
    cv2.rectangle(rgb, (89, 87), (110, 95), RGB["white"], -1)
    assert [c.color for c in segmenter.segment(rgb)] == ["gray"]


def test_frame_and_roi_validation():
    rgb, roi, segmenter = synthetic_scene()
    for invalid in (roi.astype(np.uint8), np.zeros_like(roi), np.ones_like(roi)):
        with pytest.raises(ValueError, match="ROI"):
            RGBSegmenter(invalid, min_area_px=80, max_area_px=2800)
    with pytest.raises(ValueError, match="limits"):
        RGBSegmenter(roi, min_area_px=2800, max_area_px=80)
    for invalid in (rgb[:-1], rgb.astype(np.float32), rgb[..., :2]):
        with pytest.raises(ValueError, match="RGB"):
            segmenter.segment(invalid)


def test_reference_rgb_candidate_and_manual_outline():
    path = os.environ.get("COLOR16_REFERENCE_FRAME")
    if path is None:
        pytest.skip("set COLOR16_REFERENCE_FRAME to outputs/setup/v2_rec_front_mid.png")
    assert Path(path).is_file(), path
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    assert rgb.shape == (*REFERENCE_SHAPE, 3)
    roi = polygon(REFERENCE_SHAPE, REFERENCE_ROI)
    segmenter = RGBSegmenter(roi, min_area_px=160, max_area_px=3500)
    candidates = segmenter.segment(rgb)

    assert [candidate.color for candidate in candidates] == ["gray"]
    mask = candidates[0].mask
    manual = polygon(REFERENCE_SHAPE, MANUAL_BOWL)
    assert np.count_nonzero(mask & polygon(REFERENCE_SHAPE, MANUAL_STACK)) == 0
    overlap = np.count_nonzero(mask & manual)
    assert overlap / mask.sum() >= 0.98
    assert overlap / np.count_nonzero(mask | manual) >= 0.55
    assert len(RGBTracker(REFERENCE_SHAPE).update(candidates)) == 1
