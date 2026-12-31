"""CPU unit tests for P2 upgrades: known-radius tracker, low-altitude & stacked-bowl deviations, RECAP weights."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from color16 import adv45_dual_mask as dm
from scripts.build_adv45_dualmask_dataset import recovery_flags
from scripts.train_pi05_optimized import compute_phase_weighted_loss


def test_known_radius_tracker_eliminates_close_drift():
    t_old = dm.DualMaskTracker(known_radius=False)
    t_kr = dm.DualMaskTracker(known_radius=True)
    q0 = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=np.float64)
    q_drift = q0 + np.array([0.03, 0.02, 0.0, -0.02, 0.0, 0.01, 0.0])  # ~20 mm close-window hand drift!
    h0, r0 = dm.franka_hand_fk(q0)
    tip0 = h0 + dm.TIP_M * r0[:, 2]
    pick_center = tip0 + 0.057 * r0[:, 1]
    pick_grasp = tip0.copy()

    for tr in (t_old, t_kr):
        tr._pick_center = pick_center
        tr._pick_grasp = pick_grasp
        tr._pick_radius = 0.057

    g_pick = SimpleNamespace(cue=SimpleNamespace(text="Pick the bowl."), choice=0)
    t_old.track(q0, g_pick)
    t_kr.track(q0, g_pick)
    held_old_0 = t_old._held.copy()
    held_kr_0 = t_kr._held.copy()
    assert held_kr_0[0] == pytest.approx(0.0)
    assert abs(held_kr_0[1]) == pytest.approx(0.057)
    assert held_kr_0[2] == pytest.approx(-0.018)

    # After 20 mm hand drift during close, old tracker drifts badly while known_radius stays exact!
    t_old.track(q_drift, g_pick)
    t_kr.track(q_drift, g_pick)
    assert float(np.linalg.norm(t_old._held[:2] - held_old_0[:2])) > 0.008
    assert np.allclose(t_kr._held, held_kr_0)


def test_recovery_flags_and_recap_phase_weighted_loss():
    rows = [
        {"kind": "hover", "start": 10, "end": 20},
        {"kind": "rest", "start": 50, "end": 120},  # rest is NOT a short recovery window
        {"kind": "lower", "start": 150, "end": 156},
    ]
    rec = recovery_flags(rows, frames=220, window=45)
    assert rec[19] == 0
    assert rec[20:65].all()
    assert rec[65:156].sum() == 0
    assert rec[156:201].all()
    assert rec[201:].sum() == 0

    losses = torch.tensor([1.0, 1.0, 1.0, 1.0])
    phases = torch.tensor([0, 5, 5, 5])
    levels = torch.tensor([0, 0, 2, 2])
    rec_t = torch.tensor([0, 0, 0, 1])
    # Pure phase weighting
    l_base = compute_phase_weighted_loss(losses, phases, (5,), 1.5)
    assert float(l_base) == pytest.approx(1.0)
    # Unequal losses: sample 3 (high stack + recovery) has highest weight
    losses2 = torch.tensor([0.0, 0.0, 0.0, 4.0])
    l_no_rec = compute_phase_weighted_loss(losses2, phases, (5,), 1.5, levels, 1.5)
    l_with_rec = compute_phase_weighted_loss(losses2, phases, (5,), 1.5, levels, 1.5, rec_t, 1.5)
    assert float(l_with_rec) > float(l_no_rec)
    # Advantage=0 masks a sample completely
    adv = torch.tensor([1.0, 1.0, 1.0, 0.0])
    l_adv = compute_phase_weighted_loss(losses2, phases, (5,), 1.5, levels, 1.5, rec_t, 1.5, adv)
    assert float(l_adv) == pytest.approx(0.0)


def test_deviate_place_low_and_stacked_bowl_support(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, "/home/user/Documents/ChatGPT/physical ai/astra-dispatch/v1_hybrid_1217/review/scale/return8")
    from scale.deviate import deviating, MAX_LOWER_TICKS

    class PlaceToy:
        def __init__(self, env, support_id: int, slot_xy=(7.389, 2.637)):
            self.env = env
            self.index = torch.tensor([0])
            self.phase = torch.tensor([4])
            self.phase_steps = torch.tensor([0])
            self.order = torch.tensor([[1]])
            self.support = torch.tensor([[support_id]])
            self.slots = torch.tensor([[list(slot_xy)]])
            self.active_assets = {0, 1}
            self._pos = torch.tensor([[[6.79, 2.69, 0.72], [6.79, 2.69, 0.85]]])
            self.stalled = 0
            self._grasp_offset_xy = torch.zeros(1, 2)
            self._pick_yaw = torch.zeros(1)
            self._approach_aligned = torch.tensor([True])
            self._advance_phase = torch.tensor([False])
            self.settled = torch.tensor([0])
            start_x = (6.79 if support_id >= 0 else slot_xy[0]) - 0.10
            start_y = 2.69 if support_id >= 0 else slot_xy[1]
            self.hand = torch.tensor([[start_x, start_y, 0.90]])
            self._last_hand = self.hand.clone()
            self.seen_xy = []

        def _positions(self):
            return self._pos

        def get_action(self, env):
            phase = int(self.phase[0])
            self._last_hand = self.hand.clone()
            sup = int(self.support[0, 0])
            xy = self._positions()[0, sup, :2] if sup >= 0 else self.slots[0, 0]
            self.seen_xy.append((env.tick, phase, xy.clone()))
            z_tgt = 0.90 if phase == 4 else 0.78
            self.debug_pose_target = torch.tensor([[float(xy[0]), float(xy[1]), z_tgt]])
            gap = self.debug_pose_target - self.hand
            self.pose_error = torch.tensor([[float(gap.norm()), 0.0]])
            step = gap[0].clone()
            step[:2] = step[:2] * min(1.0, 0.02 / max(float(step[:2].norm()), 1e-9))
            step[2] = max(float(step[2]), -0.012)
            self.hand = self.hand + step
            done = float(gap[0, :2].norm()) < 0.006 and abs(float(gap[0, 2])) < 0.008
            self.settled = self.settled + 1 if done else self.settled * 0
            self._advance_phase = self.settled >= 2
            return torch.zeros(1, 8)

        def advance(self):
            if bool(self._advance_phase[0]):
                self.phase = torch.tensor([{4: 5, 5: 9}[int(self.phase[0])]])
                self.phase_steps[0] = self.settled[0] = 0
            else:
                self.phase_steps += 1

    monkeypatch.setattr(
        "scale.deviate.draw",
        lambda seed, i, low=True, place_low=False: {
            "carry": {"xy": (0.025, -0.020), "yaw": 0.0},
            "lower": {"xy": (0.018, -0.010), "yaw": 0.0},  # outward (+X) at slot/white/3 -> must flip inward!
        },
    )
    # Case 1: Stacked bowl (support_id=0) gets carry deviation via slots/support=-1 without mutating _positions!
    env1 = SimpleNamespace(tick=0)
    d1 = tmp_path / "stacked"
    d1.mkdir()
    toy1 = deviating(PlaceToy(env1, support_id=0), 11, d1, low=False, rest=False, place_low=True)
    while int(toy1.phase[0]) != 9:
        assert env1.tick < 200
        toy1.get_action(env1)
        env1.tick += 1
        toy1.advance()
    toy1.save_deviations()
    rows1 = json.loads((d1 / "deviation.json").read_text())["rows"]
    assert [(r["kind"], r["phase"]) for r in rows1] == [("carry", 4)]
    assert int(toy1.support[0, 0]) == 0  # restored!

    # Case 2: Cup at outer wall slot/white/3 (support_id=-1) gets BOTH carry AND inward-flipped lower!
    env2 = SimpleNamespace(tick=0)
    d2 = tmp_path / "cup"
    d2.mkdir()
    toy2 = deviating(PlaceToy(env2, support_id=-1, slot_xy=(7.389, 2.637)), 11, d2, low=False, rest=False, place_low=True)
    while int(toy2.phase[0]) != 9:
        assert env2.tick < 200
        toy2.get_action(env2)
        env2.tick += 1
        toy2.advance()
    toy2.save_deviations()
    rows2 = json.loads((d2 / "deviation.json").read_text())["rows"]
    assert [(r["kind"], r["phase"]) for r in rows2] == [("carry", 4), ("lower", 5)]
    assert 1 <= rows2[1]["end"] - rows2[1]["start"] <= MAX_LOWER_TICKS
    assert rows2[1]["xy"][0] < 0.0  # flipped inward away from outer wall!
