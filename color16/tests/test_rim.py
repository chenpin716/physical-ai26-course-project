import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from color16.rim import detect

SHAPE = (240, 480)


def scene():
    roi = np.zeros(SHAPE, dtype=bool)
    roi[31:220, 20:450] = True
    rgb = np.full((*SHAPE, 3), (218, 208, 188), dtype=np.uint8)
    return rgb, roi


def paint_bowls(rgb, x, y, width=58, *, layers=2, tint=(1, 1, 1), lower_tint=None):
    rows, cols = np.ogrid[: rgb.shape[0], : rgb.shape[1]]
    mid = x + 0.5 * width
    offset = np.abs(cols - mid) / (0.5 * width)
    height = (0.79 + 0.26 * (layers - 2)) * width
    curve = (rows - y) / width - 0.045 * offset**2
    taper = np.clip((curve - (height / width - 0.23)) / 0.28, 0, 0.40)
    silhouette = (offset <= 1 - taper) & (curve >= 0) & (curve < height / width)
    profile = [(0, 156), (0.10, 168), (0.15, 167), (0.195, 125), (0.30, 120)]
    for n in range(layers - 1):
        step = 0.26 * n
        profile += [
            (0.325 + step, 117), (0.365 + step, 80), (0.420 + step, 79),
            (0.455 + step, 130), (0.525 + step, 133), (0.555 + step, 120),
        ]
    if layers >= 2:
        step = 0.26 * (layers - 2)
        profile += [(0.585 + step, 118), (0.635 + step, 85), (1.5 + step, 72)]
    else:
        profile += [(0.325, 116), (0.375, 80), (0.53, 71)]

    heights, levels = zip(*profile)
    luminance = np.interp(curve, heights, levels)
    rgb[silhouette] = np.clip(luminance[silhouette, None] * tint, 0, 255).astype(np.uint8)
    if lower_tint is not None:
        lower = silhouette & (curve >= 0.425)
        rgb[lower] = np.clip(luminance[lower, None] * lower_tint, 0, 255).astype(np.uint8)
    return silhouette


@pytest.mark.parametrize(
    ("x", "y", "width", "layers", "tint", "lower_tint"),
    [
        (63, 84, 55, 2, (1.13, 0.94, 0.71), None),
        (248, 71, 61, 4, (0.68, 0.77, 0.83), None),
        (165, 92, 59, 2, (1.1, 0.75, 0.73), (0.69, 0.94, 1.20)),
    ],
)
def test_top_geometry_without_color_assignment(x, y, width, layers, tint, lower_tint):
    rgb, roi = scene()
    body = paint_bowls(rgb, x, y, width, layers=layers, tint=tint, lower_tint=lower_tint)
    mask, = detect(rgb, roi)
    assert mask.shape == SHAPE and mask.dtype == np.bool_
    assert not np.any(mask & ~(roi & body))
    assert mask[y + 7, x + width // 2]
    assert not mask[y + round(0.41 * width) :].any()


@pytest.mark.parametrize("kind", ["single", "blur", "blocked_seam", "cut_roi", "flat_stripes"])
def test_rejects_missing_or_inconsistent_geometry(kind):
    rgb, roi = scene()
    if kind == "flat_stripes":
        rgb[90:135, 90:150] = 155
        rgb[99:106, 90:150] = 124
        rgb[111:118, 90:150] = 83
    else:
        paint_bowls(rgb, 90, 82, layers=1 if kind == "single" else 2)
        if kind == "blur":
            rgb = cv2.GaussianBlur(rgb, (23, 23), 6)
        elif kind == "blocked_seam":
            rgb[92:121, 108:133] = (175, 57, 119)
        elif kind == "cut_roi":
            roi[112:] = False
    assert detect(rgb, roi) == []


def test_retains_two_independent_stacks_in_one_roi():
    rgb, roi = scene()
    paint_bowls(rgb, 82, 93, layers=2)
    paint_bowls(rgb, 297, 70, layers=3)
    masks = detect(rgb, roi)
    assert len(masks) == 2
    centers = sorted(float(np.nonzero(mask)[1].mean()) for mask in masks)
    assert centers == pytest.approx([111, 326], abs=4)


def test_rgb_and_roi_validation():
    rgb, roi = scene()
    with pytest.raises(ValueError, match="RGB"):
        detect(rgb[:, :, :2], roi)
    with pytest.raises(ValueError, match="ROI"):
        detect(rgb, roi.astype(np.uint8))


def test_development_frames(monkeypatch):
    folder = os.environ.get("RIM_DEVELOPMENT_DIR")
    if folder is None:
        pytest.skip("set RIM_DEVELOPMENT_DIR to the V2 development frames")
    from color16.rim_fixture import evaluate

    monkeypatch.setattr("color16.rim_fixture.SOURCE", Path(folder))
    result = evaluate(detect)
    assert (result["stacks"], result["hits"], result["extra"]) == (7, 7, 0)
