import json
from types import SimpleNamespace as NS

import pytest
import torch

from color16.cup_trace import CupTrace, excursions


def test_recovered_and_later_tilt(tmp_path):
    order = ["black_0", "orange_0", "white_0"]
    env = NS(
        scene={
            uid: NS(data=NS(root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]])))
            for uid in order[1:]
        }
    )
    history = CupTrace(env, order, 10)
    for i, p, x in [
        (0, 3, 0.3),
        (1, 0, 0.0),
        (1, 6, 0.25),
        (1, 7, 0.3),
        (2, 0, 0.0),
        (2, 1, 0.4),
    ]:
        env.scene["orange_0"].data.root_quat_w[0, 1] = x
        history.after_action(i, p)
    env.scene["orange_0"].data.root_quat_w[0, 1] = 0.0
    history.save(tmp_path)
    d = json.loads((tmp_path / "cup_tilt.json").read_text())
    assert d["valid_actions"] == 6 and d["cups"]["white_0"]["excursions"] == []
    rows = d["cups"]["orange_0"]["excursions"]
    assert [
        (r["first_frame"], r["last_frame"], r["stage"], r["recovered"]) for r in rows
    ] == [
        (1, 1, "before_turn", True),
        (3, 4, "release_retreat", True),
        (6, 6, "later_transfer", False),
    ]
    assert rows[-1]["active_uid"] == "white_0"
    assert d["cups"]["orange_0"]["final_up"] == pytest.approx(0.68)


def test_initial_and_threshold():
    rows = excursions(
        torch.tensor([0.92, 1.0, 0.91, 1.0, 0.7]),
        [(0, 0), (0, 2), (0, 3), (0, 5)],
        0,
        ["white_0"],
    )
    assert [r["stage"] for r in rows] == ["initial", "pick", "transport_lower"]
    with pytest.raises(ValueError):
        excursions(torch.tensor([float("nan")]), [], 0, ["white_0"])


def test_no_cups(tmp_path):
    history = CupTrace(None, ["gray_1", "gray_0"], 10)
    history.after_action(0, 0)
    history.save(tmp_path)
    assert not (tmp_path / "cup_tilt.json").exists()
