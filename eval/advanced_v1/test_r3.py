"""Comprehensive CPU unit tests for adv45-v1-tcp-r3 training & eval153 online inference."""

from pathlib import Path
import json
import numpy as np
import pytest
import torch
from safetensors.torch import load_file

R3P = Path("/mnt/data2tb/adv45-v1-tcp-r3/payload")


def test_aux_targets_integrity():
    aux = load_file(str(R3P / "aux_targets.safetensors"))
    assert aux["pick_delta_m"].shape == (413814, 3)
    assert aux["pick_delta_m"].dtype == torch.float32
    assert torch.isfinite(aux["pick_delta_m"]).all()
    assert aux["onset_counts"].tolist() == [410118, 1848, 1848]
    assert int((aux["through_edge"] & aux["pick_prompt"]).sum()) == 160202
    assert int(aux["switch_near"].sum()) == 33264
    assert int(aux["first_pick"].sum()) == 22384
    assert int(aux["speed_ok"].sum()) == 333515


def test_foreground_r3_protects_all_four_marker_colors():
    import foreground_r3

    # Construct synthetic [-1, 1] 224x224 image with 4 patches (cyan, pink, amber, orange)
    img = torch.full((1, 3, 224, 224), -0.6)
    # Cyan (0, 255, 255) -> (-1, 1, 1)
    img[0, :, 40:50, 40:50] = torch.tensor([-1.0, 1.0, 1.0])[:, None, None]
    # Pink (255, 48, 204) -> (1, -0.62, 0.6)
    img[0, :, 40:50, 90:100] = torch.tensor([1.0, -0.62, 0.60])[:, None, None]
    # Amber (255, 232, 0) -> (1, 0.82, -1)
    img[0, :, 90:100, 40:50] = torch.tensor([1.0, 0.82, -1.0])[:, None, None]
    # Orange (255, 84, 0) -> (1, -0.34, -1)
    img[0, :, 90:100, 90:100] = torch.tensor([1.0, -0.34, -1.0])[:, None, None]

    _, alpha = foreground_r3.foreground(img)
    for y0, x0 in ((42, 42), (42, 92), (92, 42), (92, 92)):
        assert float(alpha[0, 0, y0, x0]) == pytest.approx(1.0, abs=1e-5)


def test_aux_r3_extract_marker_uv_and_normalized_onset():
    import aux_r3

    # Synthetic 480x640 batch: sample 0 Pick with amber box at (300, 200), sample 1 Place with pink at (420, 180)
    front = torch.zeros(2, 3, 480, 640)
    front[0, :, 195:206, 295:306] = torch.tensor([1.0, 0.91, 0.0])[:, None, None]
    front[1, :, 175:186, 415:426] = torch.tensor([1.0, 0.19, 0.80])[:, None, None]
    uv, vis = aux_r3.extract_marker_uv(front, torch.tensor([True, False]))
    assert vis.tolist() == [True, True]
    assert torch.allclose(uv[0], torch.tensor([300.0, 200.0]), atol=0.5)
    assert torch.allclose(uv[1], torch.tensor([420.0, 180.0]), atol=0.5)

    # Normalized onset loss must stay O(1.0) even with extreme 222:1 corpus counts!
    torch.manual_seed(0)
    logits = torch.zeros(4, 3, requires_grad=True)
    targets = torch.tensor([0, 0, 1, 2], dtype=torch.long)
    counts = torch.tensor([410118, 1848, 1848], dtype=torch.long)
    loss = aux_r3.normalized_onset_loss(logits, targets, counts)
    assert float(loss) == pytest.approx(np.log(3.0), rel=1e-4)  # NOT 46.4!
    loss.backward()
    assert torch.isfinite(logits.grad).all() and float(logits.grad.norm()) < 2.0

    # Full AuxiliaryR3 forward & 3D XYZ loss gradient check
    head = aux_r3.AuxiliaryR3(width=64, grid=16)
    prefix = torch.randn(2, 520, 64, requires_grad=True)
    valid = torch.ones(2, 520, dtype=torch.bool)
    valid[:, -2:] = False
    out = head(prefix, valid)
    losses = head.losses(
        out,
        uv,
        vis,
        torch.tensor([[0.2, 0.05, -0.25], [0.0, 0.0, 0.0]]),
        torch.tensor([True, True]),
        torch.tensor([True, False]),
        torch.tensor([1, 2], dtype=torch.long),
        counts,
    )
    losses["total"].backward()
    assert torch.isfinite(losses["total"])
    assert (prefix.grad[:, -2:] == 0).all()
    assert (prefix.grad[:, :256].abs().sum((1, 2)) > 0).all()


def test_mass_loss_r3_weights_and_speed_filtering():
    import data_r3

    # All ones raw MSE should yield exactly 1.0 weighted mean regardless of weights
    raw = torch.ones(4, 50, 8)
    w = torch.ones(4, 50)
    sw = torch.tensor([False, True, False, True])
    sp = torch.tensor([True, True, False, False])
    loss, m = data_r3.mass_loss_r3(raw, w, sw, sp)
    assert float(loss) == pytest.approx(1.0, rel=1e-5)
    assert float(m["arm"]) == pytest.approx(1.0, rel=1e-5)
    assert float(m["gripper"]) == pytest.approx(1.0, rel=1e-5)

    # Verify speed_ok=False gets 4x less weight than speed_ok=True
    raw2 = torch.zeros(2, 50, 8)
    raw2[0] = 1.0  # speed_ok=True -> weight 1.0
    raw2[1] = 5.0  # speed_ok=False -> weight 0.25
    loss2, _ = data_r3.mass_loss_r3(
        raw2,
        torch.ones(2, 50),
        torch.tensor([False, False]),
        torch.tensor([True, False]),
    )
    # Expected: (1.0*1.0 + 0.25*5.0) / 1.25 = 2.25 / 1.25 = 1.8
    assert float(loss2) == pytest.approx(1.8, rel=1e-5)


def test_stream_r3_within_block_oversampling():
    import stream_r3

    spec = json.loads((R3P / "dataset.json").read_text())
    aux = load_file(str(R3P / "aux_targets.safetensors"))
    order = stream_r3.BlockOrderR3(
        spec["lengths"],
        batch=64,
        switch_near=aux["switch_near"].numpy(),
        first_pick=aux["first_pick"].numpy(),
        epochs=3,
    )
    s0 = order.schedule(0)
    s1 = order.schedule(1)
    assert len(s0) == len(s1) == 3 * order.steps
    # Every mini-batch must stay strictly inside a single resident block (zero extra I/O)
    for b in s0[:50]:
        assert len(np.unique(order.group[b.numpy()])) == 1
    # Effective samples per epoch ~535k -> ~8,360 steps/epoch (~25k total steps for 3 epochs)
    assert 7500 <= order.steps <= 9500


def test_actor_r3_transit_schedule_and_open_recovery():
    import data_r3
    import support69
    from actor_r3 import OnlineR3, compute_transit
    from learning_r3 import sha as sha_r3

    # Continuous motion frames (event_switch=False) -> transit=True (keeps PhysX meas <= STEP)
    assert compute_transit(1, lift_ready=False, released=False, event_switch=False) is True
    assert compute_transit(-1, lift_ready=False, released=False, event_switch=False) is True
    assert compute_transit(-1, lift_ready=True, released=False, event_switch=False) is True
    assert compute_transit(1, lift_ready=True, released=True, event_switch=False) is True
    # Actual gripper contact switch frames (event_switch=True) -> transit=False
    assert compute_transit(1, lift_ready=False, released=False, event_switch=True) is False
    assert compute_transit(-1, lift_ready=True, released=False, event_switch=True) is False

    # OnlineR3 accepts r3 recipe and rejects mismatched version
    ok_recipe = {
        "version": data_r3.VERSION,
        "mask_version": support69.VERSION,
        "renderer_sha": sha_r3(Path(support69.__file__)),
    }
    on = OnlineR3(ok_recipe)
    assert isinstance(on.support, support69.Support)
    with pytest.raises(ValueError):
        OnlineR3({**ok_recipe, "version": "wrong"})

    # SE(3) reanchor_tcp identity & world-pose invariance test
    from actor_r3 import reanchor_tcp
    from hybrid.motion import HOME
    from timing64 import inverse

    q_anc = np.r_[HOME, 0.04, 0.04]
    z_anc = np.array([0.025, -0.018, -0.042, 0.05, -0.04, 0.08, -1.0, 1.0])
    # Identity when q_now == q_anchor
    assert np.allclose(reanchor_tcp(q_anc, q_anc, z_anc), z_anc, atol=1e-12)
    # World pose decoded from (q_now, reanchor(q_anc, q_now, z_anc)) matches (q_anc, z_anc)
    q_now = q_anc.copy()
    q_now[:7] += np.array([0.04, -0.03, 0.02, 0.03, -0.02, 0.04, -0.05])
    z_now = reanchor_tcp(q_anc, q_now, z_anc)
    goal_from_anc, ok1 = inverse(q_anc[None, :7], z_anc[None])
    goal_from_now, ok2 = inverse(q_now[None, :7], z_now[None])
    assert ok1[0] and ok2[0]
    from tcp42 import geometry

    p1, r1, _ = geometry(goal_from_anc)
    p2, r2, _ = geometry(goal_from_now)
    assert np.allclose(p1, p2, atol=1e-4)
    assert np.allclose(r1, r2, atol=1e-3)


def test_scan_r3_table14_verified():
    p = Path(__file__).resolve().parent / "sam31_t14_verify.json"
    assert p.exists()
    d = json.loads(p.read_text())
    assert d["old_ok"] is False
    assert d["new_ok"] is True
    assert d["color"] == "gray" and d["kind"] == "bowl" and d["level"] == 0
    assert d["xy_err_mm"] < 5.0


def _make_fake_target(uid, color, kind, x, y, level=0):
    from types import SimpleNamespace

    mask = np.zeros((480, 640), dtype=bool)
    u = int(np.clip(320 + (x - 7.0) * 600, 30, 610))
    v = int(np.clip(320 + (y - 3.0) * 400, 30, 450))
    mask[v - 12 : v + 12, u - 12 : u + 12] = True
    return SimpleNamespace(
        uid=uid,
        color=color,
        kind=kind,
        mask=mask,
        u=float(u),
        v=float(v),
        est_x=float(x),
        est_y=float(y),
        est_height=0.054 + 0.034 * level if kind == "bowl" else 0.093,
        est_level=level,
        tick=60,
        profile="adv45",
        pickable=True,
    )


def test_network_r3_v1_exact_12_and_v2_frontier_20():
    from time import perf_counter
    from types import SimpleNamespace
    import network_r3

    # 1. Tier-1 exact solve for n=12 V1 scene (4 bowl stacks + 8 cups) — previously crashed guard6 (n<=10)!
    targets12 = []
    for k in range(4):
        targets12.append(_make_fake_target(f"o{k}", "orange", "cup", 6.80 + 0.11 * k, 2.95))
        targets12.append(_make_fake_target(f"w{k}", "white", "cup", 6.80 + 0.11 * k, 3.12))
    for k in range(2):
        targets12.append(_make_fake_target(f"b{k}", "black", "bowl", 6.82 + 0.16 * k, 3.28, level=1))
        targets12.append(_make_fake_target(f"g{k}", "gray", "bowl", 7.14 + 0.16 * k, 3.28, level=1))
    ep12 = SimpleNamespace(
        placed={},
        cup_columns={"orange": (0, 1, 2, 3), "white": (0, 1, 2, 3)},
    )
    t0 = perf_counter()
    net12 = network_r3.NetworkR3(ep12, targets12, np.array([7.0, 2.7]))
    sol12 = net12.solve()
    dt12_ms = (perf_counter() - t0) * 1000.0
    assert net12.tier == "exact"
    assert net12.total_visible == 12 and net12.n == 12
    assert len(sol12.first) >= 1
    tr12 = sol12.trace()
    assert len(tr12["path"]) == 12
    assert dt12_ms < 2500.0

    # 2. Tier-2 V2 stress test with n=20 visible objects (4 bowls + 8 cups + 3 spoons + 3 forks + 2 trash)!
    targets20 = list(targets12)
    extra_slots = {
        "slot/trash/0": (7.35, 2.80),
        "slot/spoon/0": (6.65, 2.82),
        "slot/spoon/1": (6.65, 2.88),
        "slot/spoon/2": (6.65, 2.94),
        "slot/fork/0": (6.72, 2.82),
        "slot/fork/1": (6.72, 2.88),
        "slot/fork/2": (6.72, 2.94),
    }
    for k in range(3):
        targets20.append(_make_fake_target(f"sp{k}", "silver", "spoon", 6.85 + 0.08 * k, 2.82))
        targets20.append(_make_fake_target(f"fk{k}", "steel", "fork", 7.10 + 0.08 * k, 2.82))
    for k in range(2):
        targets20.append(_make_fake_target(f"tr{k}", "wrapper", "trash", 6.95 + 0.08 * k, 3.05))
    assert len(targets20) == 20

    t1 = perf_counter()
    net20 = network_r3.NetworkR3(ep12, targets20, np.array([7.0, 2.7]), extra_slots=extra_slots)
    sol20 = net20.solve()
    dt20_ms = (perf_counter() - t1) * 1000.0
    assert net20.tier == "frontier_subgraph"
    assert net20.total_visible == 20 and net20.n <= network_r3.FRONTIER_K
    tr20 = sol20.trace()
    assert len(tr20["path"]) == net20.n
    # Trash should be included in the active priority frontier
    frontier_uids = {t.uid for t in net20.targets}
    assert "tr0" in frontier_uids or "tr1" in frontier_uids
    assert dt20_ms < 500.0

    # Exceeding MAX_VISIBLE_OBJECTS=20 must fail cleanly
    with pytest.raises(Exception):
        network_r3.NetworkR3(
            ep12,
            targets20 + [_make_fake_target("extra", "wrapper", "trash", 7.0, 3.0)],
            np.array([7.0, 2.7]),
            extra_slots=extra_slots,
        )


def test_eval_closed_loop_r3_report_format():
    from eval_closed_loop_r3 import clean_sim_env, format_report_md

    env = clean_sim_env()
    assert "adv45-v1-tcp-r3" not in env.get("PYTHONPATH", "")
    md = format_report_md(
        dict(
            suite="single16",
            mode="r3",
            checkpoint="/tmp/epoch1",
            adapter_sha="abcdef1234567890",
            totals=dict(
                tables=1,
                total_objects=1,
                started=1,
                entered_zone=1,
                closed=1,
                lifted=1,
                qualified=1,
                wrong_basket=0,
                full_success=1,
                open_hold_recoveries=0,
                actions=120,
            ),
            trials=[
                dict(
                    trial=1,
                    total_objects=1,
                    qualified=1,
                    stage="complete",
                    reason="open and stable RGB",
                    transfers=[
                        dict(
                            selected="gray",
                            err_at_100mm_mm=12.4,
                            err_at_50mm_mm=8.1,
                            entered_grasp_zone=True,
                            closed=True,
                            lift=True,
                            release=True,
                        )
                    ],
                )
            ],
        )
    )
    assert "single16 / r3" in md and "12.4" in md and "8.1" in md


def test_handoff_r3_positives_and_dangerous_negatives():
    """Verify Section 2.C / §4 ④ safe handoff: passes valid rim-grasp depths, rejects ALL dangerous negatives."""
    import handoff_r3
    from hybrid.motion import Box, HOME, Load, clear as base_clear, ik, scene_boxes

    boxes = tuple(scene_boxes([], {}))
    cup_load = Load(cup=True, side=1, half_x=0.056, yaw=0.0, compact=True)
    align_z = 0.8063  # nominal cup rim height (709.3 mm bottom -> only 0.3 mm margin in base_clear)

    # 1. Valid positive: cup grasped 4.0 mm further down rim (802.3 mm), holding or lifting UP
    q_deep4 = ik(HOME, np.array([7.00, 2.95, align_z - 0.004]), 0.0, 0.081)
    q_lift = ik(q_deep4, np.array([7.00, 2.95, align_z + 0.002]), 0.0, 0.081)
    assert base_clear(np.stack([q_deep4, q_lift]), boxes, cup_load) is False
    tracker = handoff_r3.HandoffDepthTracker(align_z)
    d = tracker.update(-1, 0.0417, align_z - 0.004, lift_ready=False)
    assert 0.004 <= d <= handoff_r3.MAX_GRASP_DEPTH_M and not tracker.locked
    assert handoff_r3.clear_r3(np.stack([q_deep4, q_lift]), boxes, cup_load, grasp_depth_m=d) is True

    # 2. Tracker allows bounded 10mm window while fingers closing (>25mm), locks on pinch (<=25mm), resets on lift
    d_locked = tracker.update(-1, 0.006, align_z - 0.004, lift_ready=False)
    assert tracker.locked and abs(d_locked - 0.007) < 1e-6
    # Pushing deeper after pinch MUST NOT increase depth_m
    d_after = tracker.update(-1, 0.006, align_z - 0.009, lift_ready=False)
    assert d_after == d_locked
    # Once lifted, depth resets strictly to 0.0
    assert tracker.update(-1, 0.006, align_z + 0.08, lift_ready=True) == 0.0

    # 3. Dangerous Negative A: Too deep (-15 mm below nominal rim > 10 mm max) -> REJECTED!
    q_too_deep = ik(HOME, np.array([7.00, 2.95, align_z - 0.015]), 0.0, 0.081)
    assert handoff_r3.clear_r3(q_too_deep, boxes, cup_load, grasp_depth_m=handoff_r3.MAX_GRASP_DEPTH_M) is False

    # 4. Dangerous Negative B: Active downward push (-5 mm) while below nominal clearance -> REJECTED!
    q_push_down = ik(q_deep4, np.array([7.00, 2.95, align_z - 0.009]), 0.0, 0.081)
    assert handoff_r3.clear_r3(np.stack([q_deep4, q_push_down]), boxes, cup_load, grasp_depth_m=0.009) is False

    # 5. Dangerous Negative C: Lateral collision with neighbor obstacle box -> REJECTED!
    neighbor = Box(center=(7.00, 3.03, 0.76), half=(0.04, 0.04, 0.05), tag="neighbor", cylinder=False)
    assert handoff_r3.clear_r3(np.stack([q_deep4, q_lift]), boxes + (neighbor,), cup_load, grasp_depth_m=d) is False

    # 6. Dangerous Negative D: Requesting grasp_depth_m > MAX_GRASP_DEPTH_M -> REJECTED!
    assert handoff_r3.clear_r3(q_deep4, boxes, cup_load, grasp_depth_m=0.025) is False

    # 7. Dangerous Negative E: 3-step forecast downward push > MAX_FORECAST_PUSH_M (4.0 mm) -> REJECTED!
    q_push_42 = ik(q_deep4, np.array([7.00, 2.95, align_z - 0.0082]), 0.0, 0.081)
    assert (
        handoff_r3.clear_r3(
            np.stack([q_deep4, q_push_42]),
            boxes,
            cup_load,
            grasp_depth_m=0.010,
            max_downward_push_m=handoff_r3.MAX_FORECAST_PUSH_M,
        )
        is False
    )

    # 8. Tilt-aware _envelope lock: replay handoff-r1 real veto states (t03/t04/t07/t08/t16 PASS, t05 bowl REJECTED)
    h1_run = Path("/mnt/nvme2/work/physical-ai-v2/runs/v1-r3-epoch150-single16-chunk8-handoff-r1")
    if (h1_run / "summary.json").exists():
        from hybrid.motion import fk

        summary = json.loads((h1_run / "summary.json").read_text())
        for tn in (3, 4, 7, 8, 16):
            tr = summary["trials"][tn - 1]
            tf = tr["transfers"][0]
            v = tf["veto"]
            offset = tf["offset"]
            vboxes = tuple(Box(tuple(b["center"]), tuple(b["half"]), b["tag"], b["cylinder"], b["upright_cup"]) for b in v["boxes"])
            vload = Load(**v["load"])
            tk = handoff_r3.HandoffDepthTracker(tf["align"][2])
            tr_rows = [
                json.loads(line)
                for line in (h1_run / f"trial-{tn:02d}" / "trace.jsonl").read_text().splitlines()
                if line.strip()
            ]
            for rr in tr_rows:
                qq = np.array(rr["after"], float)
                nn, rrm, _ = fk(qq[:7])
                tz = float((nn[0, -1] + offset * rrm[0, :, 2])[2])
                tk.update(int(rr["action"][7]), float(qq[7:].sum()), tz, lift_ready=False, q=qq, load=vload)
                if tk.locked:
                    break
            assert tk.locked and 0.0 < tk.depth_m <= handoff_r3.MAX_GRASP_DEPTH_M
            # Pushing deeper after pinch MUST NOT increase locked depth
            prev_d = tk.depth_m
            assert tk.update(-1, 0.005, tf["align"][2] - 0.015, lift_ready=False, q=np.array(v["q"], float), load=vload) == prev_d
            a = handoff_r3.checked_step_r3(
                np.array(v["q"], float),
                np.array(v["velocity"], float),
                np.array(v["tcp"], float),
                vboxes,
                vload,
                transit=bool(v["transit"]),
                grasp_depth_m=tk.depth_m,
            )
            assert a.shape == (8,) and np.isfinite(a).all()

        # Negative F: t05 black bowl descended >10 mm before pinch -> MUST STILL BE REJECTED!
        tf5 = summary["trials"][4]["transfers"][0]
        v5 = tf5["veto"]
        boxes5 = tuple(Box(tuple(b["center"]), tuple(b["half"]), b["tag"], b["cylinder"], b["upright_cup"]) for b in v5["boxes"])
        load5 = Load(**v5["load"])
        from hybrid.vision import Reobserve

        with pytest.raises(Reobserve):
            handoff_r3.checked_step_r3(
                np.array(v5["q"], float),
                np.array(v5["velocity"], float),
                np.array(v5["tcp"], float),
                boxes5,
                load5,
                transit=bool(v5["transit"]),
                grasp_depth_m=handoff_r3.MAX_GRASP_DEPTH_M,
            )

        # Negative G: t15 carry collision with red basket wall -> MUST STILL BE REJECTED!
        tf15 = summary["trials"][14]["transfers"][0]
        v15 = tf15["veto"]
        boxes15 = tuple(Box(tuple(b["center"]), tuple(b["half"]), b["tag"], b["cylinder"], b["upright_cup"]) for b in v15["boxes"])
        load15 = Load(**v15["load"])
        with pytest.raises(Reobserve):
            handoff_r3.checked_step_r3(
                np.array(v15["q"], float),
                np.array(v15["velocity"], float),
                np.array(v15["tcp"], float),
                boxes15,
                load15,
                transit=bool(v15["transit"]),
                grasp_depth_m=0.0,
            )

    # 9. Replay handoff-r3 real pinch-dwell vetoes: t03/t04/t07/t08/t15 PASS (3-step <= 3mm, depth <= locked), t16 (>10mm) REJECTED
    h3_run = Path("/mnt/nvme2/work/physical-ai-v2/runs/v1-r3-epoch150-single16-chunk8-handoff-r3")
    if (h3_run / "summary.json").exists():
        from hybrid.motion import fk
        from hybrid.vision import Reobserve

        s3 = json.loads((h3_run / "summary.json").read_text())
        for tn in (3, 4, 7, 8, 15):
            tf = s3["trials"][tn - 1]["transfers"][0]
            v = tf["veto"]
            vboxes = tuple(Box(tuple(b["center"]), tuple(b["half"]), b["tag"], b["cylinder"], b["upright_cup"]) for b in v["boxes"])
            vload = Load(**v["load"])
            tk = handoff_r3.HandoffDepthTracker(tf["align"][2])
            for rr in (json.loads(l) for l in (h3_run / f"trial-{tn:02d}" / "trace.jsonl").read_text().splitlines() if l.strip()):
                qq = np.array(rr["after"], float)
                nn, rrm, _ = fk(qq[:7])
                tz = float((nn[0, -1] + tf["offset"] * rrm[0, :, 2])[2])
                tk.update(int(rr["action"][7]), float(qq[7:].sum()), tz, lift_ready=False, q=qq, load=vload)
                if tk.locked:
                    break
            a = handoff_r3.checked_step_r3(
                np.array(v["q"], float),
                np.array(v["velocity"], float),
                np.array(v["tcp"], float),
                vboxes,
                vload,
                transit=bool(v["transit"]),
                grasp_depth_m=tk.depth_m,
            )
            assert a.shape == (8,) and np.isfinite(a).all()

        # Negative H: t16 (>10 mm floor deficit) MUST STILL BE REJECTED!
        tf16 = s3["trials"][15]["transfers"][0]
        v16 = tf16["veto"]
        boxes16 = tuple(Box(tuple(b["center"]), tuple(b["half"]), b["tag"], b["cylinder"], b["upright_cup"]) for b in v16["boxes"])
        load16 = Load(**v16["load"])
        with pytest.raises(Reobserve):
            handoff_r3.checked_step_r3(
                np.array(v16["q"], float),
                np.array(v16["velocity"], float),
                np.array(v16["tcp"], float),
                boxes16,
                load16,
                transit=bool(v16["transit"]),
                grasp_depth_m=handoff_r3.MAX_GRASP_DEPTH_M,
            )


def test_physics_guard_mode():
    """Verify clear_physics / checked_step_physics: keeps table/limits/self-collision, skips inflated AABBs."""
    import handoff_r3
    from hybrid.motion import HOME, L, LIMITS, ik

    # Valid home & cup-height poses pass clear_physics
    assert handoff_r3.clear_physics(HOME) is True
    q_cup = ik(HOME, np.array([7.00, 2.95, 0.80]), 0.0, 0.081)
    assert handoff_r3.clear_physics(np.stack([HOME, q_cup])) is True

    # Out-of-limits joint MUST be rejected
    q_oob = HOME.copy()
    q_oob[0] = LIMITS[0, 1] + 0.1
    assert handoff_r3.clear_physics(q_oob) is False

    # Finger crashing through table floor MUST be rejected
    q_floor = ik(HOME, np.array([7.00, 2.95, L.TABLE_Z - 0.02]), 0.0, 0.081)
    assert handoff_r3.clear_physics(q_floor) is False

    # Soft delta-scaling fallback: large valid TCP delta recovers cleanly inside STEP & table bounds
    q9 = np.r_[HOME, 0.04, 0.04]
    vel = np.zeros(7, dtype=float)
    z_big = np.array([0.08, -0.06, -0.05, 0.15, -0.10, 0.12, -1.0, 1.0])
    a = handoff_r3.checked_step_physics(q9, vel, z_big, transit=True)
    assert a.shape == (8,) and np.isfinite(a).all()
    assert abs(a[:7] - HOME).max() <= handoff_r3.STEP + 0.002 + 1e-6

    # Small step (<= 0.016) fast path matches normal clear_physics
    q_small = HOME + np.array([0.01, -0.005, 0.0, 0.008, 0.0, 0.0, 0.0])
    assert handoff_r3.clear_physics(np.stack([HOME, q_small])) is True


def test_merge_lora_adapters_and_reanchor_cache():
    """Verify deploy-time LoRA weight folding and cached anchor-pose reanchor_tcp."""
    import torch.nn as nn
    import actor_r3
    import model_r3
    from hybrid.motion import HOME
    from tcp42 import geometry

    torch.manual_seed(0)

    class ToyBlock(nn.Module):
        def __init__(self, dtype):
            super().__init__()
            self.q_proj = model_r3.LoRA(nn.Linear(64, 48, bias=True).to(dtype), rank=8)
            self.v_proj = model_r3.LoRA(nn.Linear(64, 48, bias=False).to(dtype), rank=8)
            nn.init.normal_(self.q_proj.down.weight, std=0.05)
            nn.init.normal_(self.q_proj.up.weight, std=0.05)
            nn.init.normal_(self.v_proj.down.weight, std=0.05)
            nn.init.normal_(self.v_proj.up.weight, std=0.05)

        def forward(self, x):
            return self.q_proj(x) + self.v_proj(x)

    # FP32 exact equivalence
    blk_f32 = ToyBlock(torch.float32).eval()
    x32 = torch.randn(2, 5, 64, dtype=torch.float32)
    with torch.no_grad():
        ref32 = blk_f32(x32)
    assert actor_r3.merge_lora_adapters(blk_f32) == 2
    assert not any(isinstance(m, model_r3.LoRA) for m in blk_f32.modules())
    with torch.no_grad():
        got32 = blk_f32(x32)
    assert float((ref32 - got32).abs().max()) < 1e-5

    # BF16 tight equivalence
    blk_bf16 = ToyBlock(torch.bfloat16).eval()
    x16 = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        ref16 = blk_bf16(x16)
    assert actor_r3.merge_lora_adapters(blk_bf16) == 2
    with torch.no_grad():
        got16 = blk_bf16(x16)
    assert float((ref16 - got16).abs().max()) < 3e-2

    # Cached anchor_pose reanchor_tcp is bit-identical to uncached
    q_anc = np.r_[HOME, 0.04, 0.04]
    q_cur = q_anc + np.array([0.02, -0.015, 0.01, 0.02, -0.01, 0.015, -0.02, 0.0, 0.0])
    z_anc = np.array([0.04, -0.03, -0.05, 0.08, -0.06, 0.05, -1.0, 1.0])
    p_anc, r_anc, _ = geometry(q_anc[:7][None])
    z_uncached = actor_r3.reanchor_tcp(q_anc, q_cur, z_anc)
    z_cached = actor_r3.reanchor_tcp(q_anc, q_cur, z_anc, anchor_pose=(p_anc, r_anc))
    assert np.array_equal(z_uncached, z_cached)


def test_persistent_sam31_auto_respawn():
    """Verify PersistentSam31 transparently respawns once on worker socket failure."""
    import eval_closed_loop_r3 as ev

    created = []

    class FakeSam:
        def __init__(self, idx):
            self.idx = idx
            self.closed = False
            self.calls = 0

        def infer(self, rgb, prompts, threshold):
            self.calls += 1
            if self.idx == 0 and self.calls == 2:
                raise ConnectionError("worker died")
            return [("white", 0.95, np.ones((4, 4), dtype=bool))]

        def close(self):
            self.closed = True

    def factory():
        w = FakeSam(len(created))
        created.append(w)
        return w

    holder = ev.PersistentSam31(factory)
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    assert len(holder.infer(rgb, [], 0.5)) == 1
    assert len(created) == 1
    # Second call triggers ConnectionError -> auto-respawns worker #1 and succeeds
    assert len(holder.infer(rgb, [], 0.5)) == 1
    assert len(created) == 2 and created[0].closed is True and created[1].closed is False
    holder.close()
    assert created[1].closed is True


def test_aligned_prompt_r3_lazy_step_causal_bit_identical():
    """Verify AlignedPromptR3.step_causal + render_prompted is bit-identical to AlignedPrompt.observe."""
    from types import SimpleNamespace
    import actor_r3
    from cue90 import AlignedPrompt
    from hybrid.motion import HOME

    ckpt = Path("/mnt/data2tb/adv45-v1-tcp-r3-resume/checkpoints/epoch2")
    if not ckpt.exists():
        pytest.skip("epoch2 checkpoint not present locally")

    # Build a synthetic valid cup mask matching pilot.tracking.geometry bounds (w in [24..55], h in [32..75])
    mask = np.zeros((480, 640), dtype=bool)
    mask[300:350, 295:335] = True
    front = np.full((480, 640, 3), 180, dtype=np.uint8)
    front[300:350, 295:335] = np.array([230, 120, 40], dtype=np.uint8)

    cue = SimpleNamespace(uid="u0", slot="slot/orange/0")
    item = SimpleNamespace(
        uid="u0",
        tick=60,
        mask=mask,
        est_level=0,
        kind="cup",
        pickable=True,
        color="orange",
    )
    pick = SimpleNamespace(
        choice=0,
        cue=cue,
        tick=60,
        arcs=(0, 1, 2),
        mask=mask,
        point=(315.0, 315.0),
        axis=((310.0, 315.0), (320.0, 315.0)),
    )

    p_fast = actor_r3.AlignedPromptR3(item, pick, {}, ckpt)
    p_ref = actor_r3.AlignedPromptR3(item, pick, {}, ckpt)
    q = np.r_[HOME, 0.04, 0.04]

    for tick in range(5):
        g_fast, img_fast = p_fast.observe(tick, front, q, 1)
        g_ref, img_ref = AlignedPrompt.observe(p_ref, tick, front, q, 1)
        assert g_fast.cue == g_ref.cue
        assert np.array_equal(g_fast.mask, g_ref.mask)
        assert np.array_equal(img_fast, img_ref)
        assert p_fast.tracker.phase == p_ref.tracker.phase
        assert p_fast.online.support.tick == p_ref.online.support.tick

    # Also verify lazy step_causal alone keeps identical state when skipping render on intermediate ticks
    g5, mode5 = p_fast.step_causal(5, front, q, 1)
    g5_ref, img5_ref = AlignedPrompt.observe(p_ref, 5, front, q, 1)
    assert g5.cue == g5_ref.cue
    g5_out, img5_out = p_fast.render_prompted(front, g5, mode5)
    assert np.array_equal(img5_out, img5_ref)


def test_hover_finishes_chunk_and_returns_to_short_horizon():
    import eval_adv45_joint as ev

    row = dict(closed=False, lift=False, release=False)
    tip, slot = np.array([7.0, 2.6, 0.95]), (7.02, 2.6)
    assert ev.is_hovering(row, 20.0, 85.0, tip, slot)
    assert not ev.is_hovering(row, 46.0, 85.0, tip, slot)
    assert not ev.is_hovering(row, 20.0, 35.0, tip, slot)
    assert not ev.is_hovering(row, 20.0, 140.0, tip, slot)
    carried = dict(closed=True, lift=True, release=False)
    assert ev.is_hovering(carried, 500.0, 200.0, tip, slot)
    assert not ev.is_hovering(carried, 500.0, 200.0, np.array([7.0, 2.6, 0.85]), slot)
    assert not ev.is_hovering(carried, 500.0, 200.0, np.array([7.2, 2.6, 0.95]), slot)
    assert not ev.is_hovering(dict(carried, lift=False), 500.0, 200.0, tip, slot)
    assert not ev.is_hovering(dict(carried, release=True), 500.0, 200.0, tip, slot)


@pytest.mark.parametrize("hover,expected", [(0, 3), (48, 1)])
def test_hover_horizon_inference_count(hover, expected, monkeypatch):
    from types import SimpleNamespace
    import eval_adv45_joint as ev

    actor = ev.JointActorAdv45.__new__(ev.JointActorAdv45)
    guide = SimpleNamespace(cue=SimpleNamespace(text="Pick the bowl."))
    actor.prompt = SimpleNamespace(
        ready=False,
        step_causal=lambda *a: (guide, None),
        render_dual=lambda f, w, q, g, m: (g, f, w),
    )
    actor.pick_horizon, actor.place_horizon, actor.near_horizon = 16, 12, 4
    actor.hover_horizon, actor.grip, actor.command = hover, 1, guide.cue.text
    actor.last_front_vis = actor.last_wrist_vis = None
    actor.stats = dict(t_render_s=0.0)
    actor._clear_chunk()
    calls = []
    q = np.r_[ev.l.HOME, 0.04, 0.04]
    chunk = np.tile(np.r_[ev.l.HOME, 1.0], (50, 1))
    monkeypatch.setattr(actor, "_infer_chunk", lambda *a: calls.append(1) or chunk)
    monkeypatch.setattr(ev, "clamp_joint_action_physics", lambda q, a: a)
    for t in range(48):
        actor.act(t, None, None, q, hovering=True)
    assert len(calls) == expected
    actor.act(48, None, None, q, near_contact=True, hovering=True)
    assert len(calls) == expected + 1  # contact range always replans at the short horizon


def test_settle_respects_budget(monkeypatch):
    import eval_adv45_joint as ev

    q = np.r_[ev.l.HOME, 0.04, 0.04]
    monkeypatch.setattr(ev, "clear_physics", lambda *a: True)
    monkeypatch.setattr(ev, "measured_physics", lambda *a: None)
    for frames, ticks in ((100, 20), (195, 4)):
        status = dict(frames=frames, actions=frames - 60)
        sent = []
        ev.settle_complete(lambda a: (sent.append(a), (q, None, None))[1], q, None, None, status, 200)
        assert status["settle_ticks"] == len(sent) == ticks
        assert status["frames"] == status["actions"] + 60 < 200
        assert all(a[7] == 1.0 for a in sent)


def test_empty_sam_recovers_table11_stack():
    import cv2
    from scan_r3 import rebuild_r3
    from hybrid.vision import Reobserve

    p = Path("/mnt/nvme2/work/physical-ai-v2/runs/v1-dualmask-j200-030000-multi20-b1-r4-r3/trial-11/observations/initial.png")
    rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)[:, :640].copy()
    found = rebuild_r3(rgb, [], 60, multi_mode=True)
    assert [(t.color, t.est_level) for t in found] == [("gray", 1)]
    with pytest.raises(Reobserve):
        rebuild_r3(rgb, [], 60)
    with pytest.raises(Reobserve):
        rebuild_r3(np.full_like(rgb, 120), [], 60, multi_mode=True)


def test_joint4_command_margin_keeps_safety_limit():
    import eval_adv45_joint as ev
    from hybrid.motion import LIMITS

    q = np.r_[ev.l.HOME, 0.04, 0.04]
    q[3] = -3.0
    a = ev.clamp_joint_action_physics(q, np.r_[q[:3], -3.06, q[4:7], -1.0])
    assert a[3] == pytest.approx(LIMITS[3, 0] + 0.04, abs=1e-5)
    q[3] = -3.065  # already deep: the command must lift away from the limit
    assert ev.clamp_joint_action_physics(q, np.r_[q[:7], -1.0])[3] > q[3]
    assert not ev.clear_physics(np.r_[q[:3], LIMITS[3, 0] - 0.001, q[4:7]][None])


def test_retries_start_new_round_only_on_multi_object_tables():
    from types import SimpleNamespace as N
    from hybrid.vision import Reobserve
    import eval_adv45_joint as ev

    item, other = N(est_x=7.0, est_y=2.9), N(est_x=7.3, est_y=2.9)
    deferred = [(7.0, 2.9), (7.3, 2.9)]
    assert ev.retry_or_defer(item, [item, other], deferred, 3, 3, False) == 0
    assert deferred == [(7.0, 2.9)]
    with pytest.raises(Reobserve):
        ev.retry_or_defer(item, [item], [], 3, 3, True)


def test_grasp_horizon_only_applies_to_picks(monkeypatch):
    from types import SimpleNamespace as N
    import eval_adv45_joint as ev

    q = np.r_[ev.l.HOME, 0.04, 0.04]
    monkeypatch.setattr(ev, "clamp_joint_action_physics", lambda q, a: a)
    for text, grip, expected in (("Pick the cup.", 1, 1), ("Place the cup.", -1, 8)):
        actor = ev.JointActorAdv45.__new__(ev.JointActorAdv45)
        guide = N(cue=N(text=text))
        actor.prompt = N(ready=True, step_causal=lambda *a: (guide, None), render_dual=lambda f, w, q, g, m: (g, f, w))
        actor.pick_horizon, actor.place_horizon, actor.near_horizon = 16, 12, 4
        actor.hover_horizon, actor.grasp_horizon, actor.grip, actor.command = 48, 32, grip, text
        actor.last_front_vis = actor.last_wrist_vis = None
        actor.stats = dict(t_render_s=0.0)
        actor._clear_chunk()
        calls = []
        chunk = np.tile(np.r_[ev.l.HOME, float(grip)], (50, 1))
        monkeypatch.setattr(actor, "_infer_chunk", lambda *a: calls.append(1) or chunk)
        for t in range(32):
            actor.act(t, None, None, q, near_contact=True)
        assert len(calls) == expected


def test_height_gate_thresholds():
    import eval_adv45_joint as ev

    row = dict(closed=False, lift=False, release=False)
    assert not ev.is_too_high(row, "cup", 40.0, 0)  # a finger on the rim cannot descend
    held = dict(closed=True, lift=True, release=False)
    assert ev.is_too_high(held, "cup", 26.0, 29)
    assert not ev.is_too_high(held, "cup", 26.0, 30)  # bounded: never holds a cup forever
    assert not ev.is_too_high(held, "cup", 25.0, 0) and not ev.is_too_high(held, "bowl", 80.0, 0)
    assert not ev.is_too_high(dict(held, release=True), "cup", 80.0, 0)


@pytest.mark.parametrize("text,grip,wanted", [("Pick the cup.", 1, -1.0), ("Place the cup.", -1, 1.0)])
def test_too_high_keeps_grip_and_replans(text, grip, wanted, monkeypatch):
    from types import SimpleNamespace as N
    import eval_adv45_joint as ev

    q = np.r_[ev.l.HOME, 0.04, 0.04]
    monkeypatch.setattr(ev, "clamp_joint_action_physics", lambda q, a: a)
    actor = ev.JointActorAdv45.__new__(ev.JointActorAdv45)
    guide = N(cue=N(text=text))
    actor.prompt = N(ready=True, step_causal=lambda *a: (guide, None), render_dual=lambda f, w, q, g, m: (g, f, w))
    actor.pick_horizon, actor.place_horizon, actor.near_horizon = 16, 12, 4
    actor.grip, actor.command = grip, text
    actor.last_front_vis = actor.last_wrist_vis = None
    actor.stats = dict(t_render_s=0.0)
    actor._clear_chunk()
    calls = []
    chunk = np.tile(np.r_[ev.l.HOME, wanted], (50, 1))
    monkeypatch.setattr(actor, "_infer_chunk", lambda *a: calls.append(1) or chunk.copy())
    for t in range(3):
        _, a = actor.act(t, None, None, q, too_high=True)
        assert a[7] == grip and actor._chunk is None
    assert len(calls) == 3
    assert actor.act(3, None, None, q)[1][7] == wanted


def test_failure_streaks_count_and_reset():
    from types import SimpleNamespace as N
    import eval_adv45_joint as ev

    a, b, near = N(est_x=7.27, est_y=2.95), N(est_x=6.62, est_y=2.92), N(est_x=7.38, est_y=2.92)
    s = ev.FailureStreaks()
    for _ in range(2):
        s.failed(a)
    s.failed(b)
    assert s.exhausted() == []
    s.failed(N(est_x=7.275, est_y=2.951))  # same stack, slightly moved
    assert len(s.exhausted()) == 1
    s.succeeded(b)
    assert len(s.exhausted()) == 1
    s.succeeded(near)
    assert s.exhausted() == []


def _choice_order(monkeypatch, exhausted, feasible):
    """Order in which choose_r3 checks (uid, sweep) with a stubbed planner."""
    from types import SimpleNamespace as N
    import network_r3 as net

    ts = [_make_fake_target("g", "gray", "bowl", 7.27, 2.95), _make_fake_target("w", "white", "cup", 7.09, 3.05)]
    seen = []

    class Graph:
        tier, total_visible, n, keys, reserve, m = "exact", 2, 2, ["slot/gray/0", "slot/white/0"], np.zeros((1, 2)), [0]
        targets = all_targets = ts

        def __init__(self, *a):
            pass

        def solve(self):
            return N(first=[(1.0, 0, 0), (2.0, 1, 1)], trace=lambda first=None: dict(path=[]))

    def assemble(ep, targets, *a, **k):
        uid = current[0]
        seen.append((uid, len(targets) == 1))
        if seen[-1] not in feasible:
            raise net.Reobserve("blocked")
        j = 0 if uid == "g" else 1
        return N(place=N(slot=Graph.keys[j], uid=uid), pick=N(choice=0))

    current = [None]
    monkeypatch.setattr(net, "prepare", lambda *a: N(cup_columns={}, placed={}))
    monkeypatch.setattr(net, "NetworkR3", Graph)
    monkeypatch.setattr(net, "fk", lambda q: (np.zeros((1, 9, 3)),))
    monkeypatch.setattr(net, "align", lambda *a: None)
    monkeypatch.setattr(net, "arcs", lambda t: current.__setitem__(0, t.uid) or [0])
    monkeypatch.setattr(net, "restrictions", lambda t: [])
    monkeypatch.setattr(net, "assemble", assemble)
    net.choose_r3(ts, np.zeros(7), 0, {}, {}, exhausted_xy=exhausted)
    return seen


def test_exhausted_target_waits_for_other_targets(monkeypatch):
    gray = [(7.27, 2.95)]
    g, w, g_alone, w_alone = ("g", False), ("w", False), ("g", True), ("w", True)
    # A full check is tried with roomy, then normal padding; each narrower padding goes over all targets.
    squeezes = 4
    # no failures recorded: every check with the neighbours comes before any target is checked alone
    assert _choice_order(monkeypatch, None, {w_alone}) == [g, g, w, w, *[g, w] * squeezes, g_alone, w_alone]
    assert _choice_order(monkeypatch, [], {g}) == [g]
    # exhausted: the other target gets all its checks first
    assert _choice_order(monkeypatch, gray, {g, w_alone}) == [w, w, *[w] * squeezes, w_alone]
    # nothing else works: the exhausted target is still used
    # (the last full check of w is the resting-contact pass)
    assert _choice_order(monkeypatch, gray, {g}) == [w, w, *[w] * squeezes, w_alone, w, g]


@pytest.mark.parametrize("fails,budget,moves,ok", [(0, 9, [], True), (1, 9, [0], True), (2, 9, [0, 1], True), (3, 9, [0, 1], False), (1, 0, [], False), (1, 1, [0], False)])
def test_view_recovery_moves_only_after_failures(fails, budget, moves, ok):
    import eval_adv45_joint as ev

    state = dict(left=fails, budget=budget)
    seen = []

    def action():
        if state["left"]:
            state["left"] -= 1
            raise ev.Reobserve("no supported columns")
        return "targets"

    def retreat(k):
        seen.append(k)
        state["budget"] -= 1

    run = lambda: ev.with_reobservation(action, retreat, lambda: state["budget"] > 0)
    if ok:
        assert run() == "targets"
    else:
        with pytest.raises(ev.Reobserve):
            run()
    assert seen == moves


def test_actor_adds_target_only_for_checkpoints_that_use_it():
    from types import SimpleNamespace as N
    import eval_adv45_joint as ev

    actor = ev.JointActorAdv45.__new__(ev.JointActorAdv45)
    states = []

    class Policy:
        def predict_action_chunk(self, batch):
            states.append(batch["observation.state"].clone())
            return torch.zeros(1, 50, 8)

    actor.policy, actor.pre, actor.post = Policy(), lambda x: x, lambda x: x
    actor.device, actor.max_horizon = torch.device("cpu"), 4
    actor.stats = dict(n_infer=0, t_infer_s=0.0)
    image, q = np.zeros((480, 640, 3), np.uint8), np.arange(9.0)
    actor.infer_batch([image], [image], [q], ["Pick the cup."])
    assert states[-1].shape == (1, 9)
    actor.uses_target = True
    with pytest.raises(ValueError):
        actor.infer_batch([image], [image], [q], ["Pick the cup."])
    actor.infer_batch([image], [image], [q], ["Pick the cup."], targets=[np.arange(5) + 0.5])
    assert states[-1].shape == (1, 14) and states[-1][0, 9:].tolist() == [0.5, 1.5, 2.5, 3.5, 4.5]
