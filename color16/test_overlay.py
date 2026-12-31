import numpy as np
import pytest
from overlay import overlay, slot_mask


@pytest.fixture
def front():
    return np.random.default_rng(0).integers(0, 256, (40, 50, 3), dtype=np.uint8)


def box(shape, y0, y1, x0, x1):
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


@pytest.mark.parametrize(
    "outer, inner",
    [
        ((10, 30, 12, 40), (13, 27, 15, 37)),
        ((0, 40, 0, 50), (3, 37, 3, 47)),  # full frame: outline closes at the image border
        ((10, 16, 10, 16), (0, 0, 0, 0)),  # 6 px wide: outline only
        ((10, 17, 10, 17), (13, 14, 13, 14)),  # 7 px wide: one tinted pixel
    ],
)
def test_outline_tint_and_outside(front, outer, inner):
    mask, interior = box((40, 50), *outer), box((40, 50), *inner)
    original_front, original_mask = front.copy(), mask.copy()
    out = overlay(front, mask)

    assert out.dtype == np.uint8 and out.shape == front.shape
    assert not np.shares_memory(out, front)
    np.testing.assert_array_equal(front, original_front)
    np.testing.assert_array_equal(mask, original_mask)
    np.testing.assert_array_equal(out[~mask], front[~mask])
    assert (out[mask & ~interior] == (0, 255, 255)).all()
    expected = np.rint(front[interior] * 0.8 + np.array([0, 255, 255]) * 0.2)
    np.testing.assert_array_equal(out[interior], expected)
    np.testing.assert_array_equal(out, overlay(front, mask))


def test_known_rgb_values():
    front = np.full((9, 9, 3), (100, 100, 200), dtype=np.uint8)
    out = overlay(front, np.ones((9, 9), dtype=bool))
    assert out[4, 4].tolist() == [80, 131, 211]
    assert out[0, 0].tolist() == [0, 255, 255]


def test_read_only_and_non_contiguous_inputs(front):
    view, mask = front[::-1, ::2], box((40, 25), 5, 25, 5, 20)
    expected = overlay(view.copy(), mask)
    view.flags.writeable = mask.flags.writeable = False
    np.testing.assert_array_equal(overlay(view, mask), expected)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((40, 50, 3), np.float32),
        np.zeros((40, 50), np.uint8),
        np.zeros((40, 50, 4), np.uint8),
        np.zeros((3, 40, 50), np.uint8),
        [[[0, 0, 0]]],
    ],
)
def test_rejects_bad_front(bad):
    with pytest.raises(ValueError, match="front"):
        overlay(bad, np.ones((40, 50), dtype=bool))


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((40, 50), np.uint8),
        np.ones((50, 40), bool),
        np.ones((40, 50, 1), bool),
        np.zeros((40, 50), bool),
        None,
    ],
)
def test_rejects_bad_mask(front, bad):
    with pytest.raises(ValueError, match="mask"):
        overlay(front, bad)


def test_slot_mask_uses_xy_order_and_radius():
    mask = slot_mask((40, 50), (30, 10), 5)
    assert mask.dtype == np.bool_ and mask.shape == (40, 50)
    assert mask[10, 30] and not mask[30, 10]
    assert mask[10, 25] and mask[10, 35] and mask[5, 30] and mask[15, 30]
    assert not (mask[10, 24] or mask[10, 36] or mask[4, 30] or mask[16, 30])
    assert not mask[5, 25]  # disk, not square


@pytest.mark.parametrize("xy", [(0, 0), (49, 39), (49, 0), (0.5, 0.5)])
def test_slot_mask_clips_at_border_and_feeds_overlay(front, xy):
    mask = slot_mask((40, 50), xy, 1)
    assert mask.any()
    out = overlay(front, mask)
    np.testing.assert_array_equal(out[~mask], front[~mask])


@pytest.mark.parametrize(
    "xy", [(-1, 5), (5, -0.1), (50, 5), (49.5, 5), (5, 40), (np.nan, 5), (5, np.inf), (5,), (1, 2, 3), None, ("5", "5")]
)
def test_slot_mask_rejects_bad_center(xy):
    with pytest.raises(ValueError, match="xy"):
        slot_mask((40, 50), xy, 4)


@pytest.mark.parametrize("radius", [0, -1, 0.5, np.nan, np.inf, None, "4", True, (4, 4)])
def test_slot_mask_rejects_bad_radius(radius):
    with pytest.raises(ValueError, match="radius"):
        slot_mask((40, 50), (5, 5), radius)


@pytest.mark.parametrize("shape", [(0, 50), (40, -1), (40, 50, 3), (40.0, 50.0), 40, None])
def test_slot_mask_rejects_bad_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        slot_mask(shape, (5, 5), 4)
