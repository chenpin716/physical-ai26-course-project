from types import SimpleNamespace as NS
import torch
from color16.cup_brake import adjustment, after_cup, approach_clearance, damped_step


def test_brake_is_local_and_bounded():
    delta = adjustment(torch.tensor([.22,.169,.169,.17,.17]),
                       torch.tensor([-.1,-.12,.03,-.3,0.]),
                       torch.tensor([-.015,-.004,.001,-.015,-.002]))
    torch.testing.assert_close(delta, torch.tensor([0.,.0042,0.,.012,0.]))


def test_after_cup_bowl_damping_trigger():
    plan = [
        NS(pick=NS(text="Pick the cup."), place=NS(text="Place the cup.")),
        NS(pick=NS(text="Pick the bowl."), place=NS(text="Place the bowl.")),
        NS(pick=NS(text="Pick the bowl."), place=NS(text="Stack the bowl.")),
    ]
    assert after_cup(0, plan, 1)
    assert not after_cup(1, plan, 1)
    assert not after_cup(0, plan, 0)
    assert not after_cup(0, plan, 2)


def test_approach_clearance_lifts_low_hand_while_unaligned():
    # Far from target (xy_error=0.05) and low (z=0.18 < 0.22 bowl / 0.255 cup) -> positive lift.
    # Aligned (xy_error=0.008) -> zero lift so descent can start cleanly.
    z = torch.tensor([0.18, 0.18, 0.18, 0.28])
    xy_err = torch.tensor([0.05, 0.05, 0.008, 0.05])
    is_cup = torch.tensor([False, True, False, True])
    lift = approach_clearance(z, xy_err, is_cup)
    assert float(lift[0]) > 0.02 and float(lift[1]) > 0.02
    assert float(lift[2]) == 0.0 and float(lift[3]) == 0.0


def test_damped_step_brakes_overshoot_and_enforces_flange_floor():
    # Phase 0: approaching at 0.45 m/s with only 0.04 m left -> brakes (negative/tiny step) instead of overshooting.
    err0 = torch.tensor([[0.04, 0.0, 0.0]])
    vel0 = torch.tensor([[0.45, 0.0, 0.0]])
    out0 = damped_step(err0, vel0, torch.tensor([True]), phase=0, z_rel=torch.tensor([0.265]))
    assert float(out0[0, 0]) < 0.0
    # Phase 1: fast downward dive (-0.25 m/s) 20 mm above cup target -> brakes smoothly & respects 0.170 m flange floor.
    err1 = torch.tensor([[0.0, 0.0, -0.020], [0.0, 0.0, -0.005]])
    vel1 = torch.tensor([[0.0, 0.0, -0.25], [0.0, 0.0, -0.15]])
    out1 = damped_step(err1, vel1, torch.tensor([True, True]), phase=1, z_rel=torch.tensor([0.193, 0.168]))
    assert float(out1[0, 2]) > 0.0  # active braking before reaching rim
    assert float(out1[1, 2]) > 0.0  # hard flange floor lifts above 0.170 m


def test_hover_can_descend_above_clearance_and_stop_at_floor():
    err = torch.tensor([[0., 0., -.111], [.1, 0., -.1], [.1, 0., -.1]])
    out = damped_step(err, torch.zeros_like(err), torch.tensor([False, True, True]),
                      0, torch.tensor([.346, .32, .249]))
    torch.testing.assert_close(out[:,2],torch.tensor([-.020,-.020,.001]))


def test_descent_uses_available_distance_but_not_beyond_floor():
    err = torch.tensor([[0.,0.,-.09]]*3)
    out = damped_step(err, torch.zeros_like(err), torch.tensor([True,False,True]),
                      1,torch.tensor([.27,.135,.171]))
    torch.testing.assert_close(out[:,2],torch.tensor([-.011,-.001,-.001]))


def test_close_lead_brakes_before_nominal_height():
    err = torch.tensor([[0.,0.,-.006],[0.,0.,-.006]])
    vel = torch.tensor([[0.,0.,-.03],[0.,0.,0.]])
    out = damped_step(err,vel,torch.tensor([True,False]),1,torch.tensor([.179,.143]))
    torch.testing.assert_close(out[:,2],torch.tensor([.00255,0.]))


def test_terminal_braking_and_static_centering():
    from color16.cup_brake import terminal_xy
    e = torch.tensor([[.055, .014], [.003, -.004], [.5, 0.]])
    v = torch.tensor([[.47, .13], [0.,0.], [0.,0.]])
    out = terminal_xy(e,v)
    assert (out[0]<0).all()
    torch.testing.assert_close(out[1],.75*e[1])
    assert out.norm(dim=1).max() <= .03201


def test_cross_table_bowl_brakes_before_reaching_target():
    err = torch.tensor([[.0286, .0312, .0056]] * 2)
    vel = torch.tensor([[.301, .183, -.02]] * 2)
    step = damped_step(err, vel, torch.tensor([False, True]), 0, torch.tensor([.3, .3]))
    assert step[0, 0] < -.02
    torch.testing.assert_close(step[0, :2], step[1, :2])
    elevated = damped_step(err, vel, torch.tensor([False, False]), 0,
                           torch.tensor([.3, .3]), stacked=torch.tensor([True, False]))
    # High-speed stacked bowl also actively brakes to prevent >23 mm overshoot,
    # matching baseline at low speed (<=0.12 m/s).
    assert float(elevated[0, 0]) < -0.02
    torch.testing.assert_close(elevated[1], step[0])
    slow_vel = torch.tensor([[.08, .04, 0.]] * 2)
    slow_elev = damped_step(err, slow_vel, torch.tensor([False, False]), 0,
                            torch.tensor([.3, .3]), stacked=torch.tensor([True, False]))
    torch.testing.assert_close(slow_elev[0, :2], .75 * err[0, :2] - .095 * slow_vel[0, :2])
