"""Vertical damping for the final approach to a near-slot cup."""
import torch


def adjustment(z, vz, dz):
    # z is hand height above cup base. Target the last 4 cm before closure.
    blend = ((0.210 - z) / 0.040).clamp(0., 1.)
    slow = dz.clamp_min(-0.004) - 0.035 * vz.clamp(-0.20, 0.)
    return blend * (slow - dz).clamp(0., 0.012)


def hover_adjustment(z, vz):
    # Damp downward motion near the hover plane without changing its target.
    blend = ((0.300 - z) / 0.050).clamp(0., 1.)
    return blend * (-0.06 * vz).clamp(0., 0.018)


def approach_clearance(z, xy_error, is_cup):
    """Keep fingertips safely above the object rim until horizontally aligned."""
    z_floor = torch.where(is_cup, z.new_full(z.shape, 0.255), z.new_full(z.shape, 0.215))
    far = ((xy_error - 0.015) / 0.020).clamp(0., 1.)
    return far * (z_floor - z).clamp(0., 0.025)


def aligned_close(ready, vz, xy_error):
    # Wait for the rim grip on the return from overshoot, or a slow approach.
    return ready & (vz >= -0.03) & (xy_error <= 0.006)


def brake_enabled(phase, slot, hover, orange_hover):
    if phase == 0 and orange_hover and slot.startswith("slot/orange/"):
        return True
    return slot == "slot/white/0" and (phase == 1 or (phase == 0 and hover))


def after_cup(phase, plan, index):
    return (phase == 0 and index > 0 and plan[index - 1].place.text == "Place the cup."
            and plan[index].pick.text == "Pick the bowl.")


def _clip_xy(vec, max_norm):
    norm = torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
    return vec * (max_norm / norm.clamp_min(max_norm))


def terminal_xy(err, vel):
    # The hand can coast for ~5 ticks at 30 Hz. Begin braking before the
    # acquisition radius, with less damping at low speed for final centering.
    speed = torch.linalg.vector_norm(vel, dim=1, keepdim=True)
    damping = .095 + .065 * ((speed - .10) / .20).clamp(0., 1.)
    return _clip_xy(.75 * err - damping * vel, .032)


def damped_step(err, vel, is_cup, phase, z_rel, aligned=None, *, stacked=None):
    """Critically damped Cartesian PD step for zero-overshoot approach and flange-safe descent."""
    xy_err = err[:, :2]
    xy_vel = vel[:, :2]
    xy_norm = torch.linalg.vector_norm(xy_err, dim=-1)
    if phase == 0:
        dxy = terminal_xy(xy_err, xy_vel)
        if stacked is not None:
            # Preserve gentle low-speed centering on elevated rims while applying
            # full high-speed braking (>0.12 m/s) so stacked bowls don't overshoot >23 mm.
            speed = torch.linalg.vector_norm(xy_vel, dim=1, keepdim=True)
            s_damp = .095 + .065 * ((speed - .12) / .18).clamp(0., 1.)
            lifted = _clip_xy(.75 * xy_err - s_damp * xy_vel, .032)
            dxy = torch.where(stacked[:, None], lifted, dxy)
        dz = (0.60 * err[:, 2] - 0.085 * vel[:, 2]).clamp(-0.020, 0.024)
        z_safe = torch.where(is_cup, z_rel.new_full(z_rel.shape, 0.250), z_rel.new_full(z_rel.shape, 0.210))
        far = ((xy_norm - 0.015) / 0.020).clamp(0.0, 1.0)
        # Bound downward travel only while crossing. A zero minimum step
        # above the floor would forbid descending to the hover target.
        clearance = (z_safe - z_rel).clamp(-0.020, 0.022)
        dz = torch.lerp(dz, torch.maximum(dz, clearance), far)
        return torch.cat((dxy, dz[:, None]), dim=1)
    # Phase 1: lock XY tightly over the rim and descend monotonically with zero Z overshoot
    # so the gripper flange never contacts the cup/bowl rim (target_z = 0.173 cup / 0.137 bowl).
    dxy = _clip_xy(0.70 * xy_err - 0.085 * xy_vel, 0.014)
    # The hand keeps descending for several ticks after the close command.
    # Aim 6 mm above nominal during approach; the original close target stays fixed.
    dz = (0.45 * (err[:, 2] + .006) - 0.085 * vel[:, 2]).clamp(-0.011, 0.014)
    can_lower = xy_norm <= 0.010
    if aligned is not None:
        can_lower = can_lower & aligned
    dz = torch.where(can_lower, dz, dz.clamp_min(0.0))
    z_floor = torch.where(is_cup, z_rel.new_full(z_rel.shape, 0.170), z_rel.new_full(z_rel.shape, 0.134))
    dz = torch.maximum(dz, (z_floor - z_rel).clamp(-0.011, 0.012))
    return torch.cat((dxy, dz[:, None]), dim=1)


def brake(expert, env, action):
    if len(expert.plans) != 1:
        raise ValueError("single-lane probe only")
    phase = int(expert.phase[0])
    stack_transfer = (phase == 4 and getattr(expert, "hover_brake", False)
                      and expert.plans[0][int(expert.index[0])].place.level == 3)
    if phase not in (0, 1) and not stack_transfer:
        return action
    hover = getattr(expert, "hover_brake", False)
    if not hover:
        slot = expert.plans[0][int(expert.index[0])].place.slot
        damping = getattr(expert, "bowl_damping", False) and after_cup(
            phase, expert.plans[0], int(expert.index[0])
        )
        if not (damping or brake_enabled(phase, slot, hover, getattr(expert, "orange_hover", False))):
            return action
    robot = env.scene["robot"]
    q = robot.data.joint_pos[:, expert._arm_ids]
    qd = robot.data.joint_vel[:, expert._arm_ids]
    jac = robot.root_physx_view.get_jacobians()[:, expert._jac_id, :, expert._arm_ids]
    obj = expert.order[expert._row, expert.index]
    hand = robot.data.body_link_pose_w[:, expert._hand_id, :3]
    z = hand[:, 2] - expert._positions()[expert._row, obj, 2]
    vel = (jac[:, :3] @ qd.unsqueeze(-1)).squeeze(-1)
    err = expert.debug_pose_target - hand
    xy_error = torch.linalg.vector_norm(err[:, :2], dim=-1)
    if phase == 1 and getattr(expert, "settle_pick", False):
        ready = aligned_close(expert._advance_phase, vel[:, 2], xy_error)
        # Leave the original retry and timeout decisions intact at step 60 onward.
        expert._advance_phase = torch.where(expert.phase_steps < 60, ready, expert._advance_phase)
    d_cmd = (jac[:, :3] @ (action[:, :7] - q).unsqueeze(-1)).squeeze(-1)
    if hover:
        if stack_transfer:
            # Preserve the high-carry clearance and commanded wrist rotation.
            blend = ((.18 - xy_error) / .05).clamp(0., 1.)
            xy = terminal_xy(err[:, :2], vel[:, :2])
            d_des = torch.cat((torch.lerp(d_cmd[:, :2], xy, blend[:, None]), d_cmd[:, 2:]), dim=1)
            moving = torch.linalg.vector_norm(vel[:, :2], dim=1) > .12
            expert._abort |= expert._advance_phase & moving & (expert.phase_steps >= expert._timeout[4])
            expert._advance_phase &= ~moving
        else:
            from color16.expert import table_bowl
            source_z = expert._start[expert._row, obj, 2] - env.scene.env_origins[:, 2]
            stacked = expert._bowl[obj] & ~table_bowl(expert._bowl[obj], source_z)
            d_des = damped_step(
                err, vel, expert._cup[obj], phase, z,
                aligned=getattr(expert, "_approach_aligned", None), stacked=stacked,
            )
        residual = torch.cat((d_des - d_cmd, torch.zeros_like(d_cmd)), dim=1)
        inv = torch.linalg.solve(jac @ jac.transpose(1, 2) + expert._damping, jac)
        cmd = action[:, :7] + (inv.transpose(1, 2) @ residual.unsqueeze(-1)).squeeze(-1)
        active = ~expert._retract & ~expert.env_done
    else:
        add = hover_adjustment(z, vel[:, 2]) if phase == 0 else adjustment(z, vel[:, 2], d_cmd[:, 2])
        inv = torch.linalg.solve(jac @ jac.transpose(1, 2) + expert._damping, jac)
        cmd = action[:, :7] + inv[:, 2] * add[:, None]
        active = (add > 0) & ~expert._retract & ~expert.env_done
    cmd = q + (cmd - q).clamp(-0.22, 0.22)
    cmd = cmd.clamp(expert._limits[..., 0], expert._limits[..., 1])
    return torch.cat((torch.where(active[:, None], cmd, action[:, :7]), action[:, 7:]), dim=1)
