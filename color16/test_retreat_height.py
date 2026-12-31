from color16.retreat_height import retreat_height
from color16.layout import L
import pytest


def test_stack_height():
    base = 1.009
    for phase in range(7):
        assert retreat_height(base, phase, 3) == base
    for level in range(2):
        assert retreat_height(base, 7, level) == base
    for level in (2, 3):
        assert retreat_height(base, 7, level) - level*L.BOWL_STACK_STEP == pytest.approx(base-L.BOWL_STACK_STEP)

def test_only_fourth_release_changes():
    for level in range(4):
        for phase in range(8):
            expected = 1.077 if (level, phase) == (3, 7) else 1.009
            assert retreat_height(1.009, phase, level, fourth_only=True) == pytest.approx(expected)
