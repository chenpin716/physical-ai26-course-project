from types import SimpleNamespace as NS

import numpy as np
import pytest

from color16.raw_episode import FIELDS, RawEpisode, read
from color16.transfer_screen import TransferScreen, demonstrated_mask


def test_prefix_is_unpublished_and_cannot_mutate_capture(tmp_path):
    raw = RawEpisode(tmp_path / "raw", 2)
    with pytest.raises(ValueError, match="empty"):
        raw.front_prefix()
    obs = {k: np.zeros((1, *shape), dtype) for k, (dtype, shape) in FIELDS.items()}
    raw.append(0, obs, obs["action"])
    prefix = raw.front_prefix()
    assert prefix.shape == (1, 480, 640, 3) and not prefix.flags.writeable
    assert not (raw.path / "manifest.json").exists()
    obs["front"].fill(71)
    raw.append(1, obs, obs["action"])
    raw.close(complete=True)
    assert not prefix.any() and (read(raw.path, 2)["front"][1] == 71).all()


def test_screen_uses_completed_interval(monkeypatch):
    import color16.transfer_screen as screen
    calls = []
    monkeypatch.setattr(screen, "demonstrated_mask", lambda *args: calls.append(args))
    g = TransferScreen(None, {"black_0": (7, 3, .71)})
    raw = NS(front_prefix=lambda: "rgb")
    p = dict(phase=0, index=0, step=0, uid="black_0", target="black_0",
             text="Pick the bowl.", poses={"black_0": (7, 3, .71)})
    g.transition(p, raw, False, .008)
    g.transition(dict(p, phase=4, step=89, poses={"black_0": (7, 3, .8)}), raw, False, 0.)
    assert not calls
    g.transition(dict(p, index=1, step=218), raw, False, 0.)
    assert calls == [(None, "rgb", "black_0", "Pick the bowl.", 0, 89, 218, (7, 3, .71))]


@pytest.mark.parametrize("retry,drift,error", [(True, 0, "retry"), (False, .00801, "displaced"),
                                                (False, float("nan"), "displaced")])
def test_no_recovery_for_irreversible_failure(retry, drift, error):
    with pytest.raises(ValueError, match=error):
        TransferScreen(None, {}).transition({"phase": 2}, None, retry, drift)


def test_missing_lift():
    screen = TransferScreen(None, {"black_0": (7, 3, .71)})
    p = dict(phase=0, uid="black_0", poses={"black_0": (7, 3, .74)})
    screen.transition(p, None, False, 0.)
    with pytest.raises(ValueError, match="not lifted"):
        screen.transition(dict(p, phase=4), None, False, 0.)


def test_rgb_gate_requires_change_and_audit_agreement(monkeypatch):
    import placement
    frames = np.zeros((9, 480, 640, 3), np.uint8)
    mask = np.zeros(frames.shape[1:3], bool)
    mask[240:252, 310:330] = True
    det = NS(candidates=lambda _: [NS(color="black", mask=mask)])
    args = det, frames, "black_0", "Pick the bowl.", 2, 4, 9, (7, 3, .71)
    with pytest.raises(ValueError, match="ambiguous"):
        demonstrated_mask(*args)
    frames[4:, 230:270, 310:330] = 200
    monkeypatch.setattr(placement, "project", lambda *p: (320, 245))
    assert np.array_equal(demonstrated_mask(*args), mask)
    monkeypatch.setattr(placement, "project", lambda *p: (345, 245))
    with pytest.raises(ValueError, match="disagrees"):
        demonstrated_mask(*args)
