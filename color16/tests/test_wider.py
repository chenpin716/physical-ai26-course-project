import math

import pytest

from color16.layout import L, basket_layout


def test_wider_baskets_keep_slot_geometry_and_table_clearance():
    base, old = basket_layout("original")
    bins, slots = basket_layout("wider")
    assert slots.keys() == old.keys()
    for color, (x, y, w, h) in bins.items():
        assert L.TABLE_X[0] + .08 <= x - w/2 < x + w/2 <= L.TABLE_X[1] - .08
        assert L.TABLE_Y[0] <= y - h/2 < y + h/2 < L.SPAWN_Y_MIN
        assert (y, w, h) == base[color][1:]
    for key, (x, y) in slots.items():
        shift = -.05 if key.split("/")[1] in ("black", "gray") else .05
        assert (x, y) == pytest.approx((old[key][0] + shift, old[key][1]))
        assert math.dist((x, y), L.ROBOT_XY) < L.REACH_RADIUS
