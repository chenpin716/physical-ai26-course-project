import math

import pytest

from color16.layout import L, basket_layout


def test_only_cups_move_away_from_base():
    base, old = basket_layout("wider")
    bins, slots = basket_layout("farther")
    assert bins["green"] == base["green"]
    x, y, w, h = base["red"]
    assert bins["red"] == pytest.approx((x, y + .020, w, h))
    assert L.SPAWN_Y_MIN - (bins["red"][1] + h / 2) >= .012
    for key, (x, y) in old.items():
        cup = key.split("/")[1] in ("orange", "white")
        assert slots[key] == pytest.approx((x, y + (.020 if cup else 0)))
        assert math.dist(slots[key], L.ROBOT_XY) < L.REACH_RADIUS
