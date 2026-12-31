from types import SimpleNamespace

import numpy as np
import pytest

from color16.layout import L
from color16.wrist_rim import RimGuard


def sample(guard, target, step, *, cross=.054, lateral=.005, width=.080, opening=1.,
           dz=.084, fitted=True, age=49, quat=(0., 1., 0., 0.)):
    xyz = (cross, lateral - .020, L.TABLE_Z + .137 + L.BOWL_STACK_STEP * target.est_level + dz)
    guard.observe(target, step, age, xyz, quat, width, [0.] * 7 + [opening],
                  np.array([0., -.020]) if fitted else None)


def bowl():
    return SimpleNamespace(kind="bowl", est_level=3, est_x=0., est_y=0.)


def test_sideways_without_prior_lock():
    g, t = RimGuard(), bowl()
    for step in range(47, 50):
        sample(g, t, step, age=step)
        assert g.lost(t, step + 1) == (step == 49)
    assert g.cross_mm == pytest.approx(54)
    assert not g.lost(t, 51) and not g.lost(bowl(), 50)
    sample(g, t, 53)
    assert not g.lost(t, 54)
    other = bowl()
    sample(g, other, 54)
    sample(g, other, 55)
    assert not g.lost(other, 56)


@pytest.mark.parametrize("change", [
    dict(cross=.023, lateral=.075), dict(dz=.035), dict(dz=.106), dict(cross=.110),
    dict(fitted=False), dict(width=.03), dict(opening=-1.), dict(age=46),
    dict(quat=(0., 2**-.5, 2**-.5, 0.)), dict(quat=(2**-.5, 2**-.5, 0., 0.)),
])
def test_only_contiguous_open_fitted_misses(change):
    g, t = RimGuard(), bowl()
    for step in range(5):
        sample(g, t, step, **(change if step == 2 else {}))
        assert not g.lost(t, step + 1)


@pytest.mark.parametrize("kind,level", [("bowl", 1), ("cup", 3)])
def test_other_targets_unchanged(kind, level):
    g, t = RimGuard(), bowl()
    t.kind, t.est_level = kind, level
    for step in range(4):
        sample(g, t, step)
        assert not g.lost(t, step + 1)
