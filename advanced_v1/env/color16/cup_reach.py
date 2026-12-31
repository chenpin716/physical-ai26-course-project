"""Isolated pilot: prioritize cup position when elbow travel is exhausted."""
import torch


def bounded_step(jac, target, lower, upper):
    # Project onto the available joint range. Re-solve the residual with saturated
    # columns removed. Translation has priority over matching the exact wrist angle.
    weight = jac.new_tensor([1., 1., 1., .06, .06, .10])
    j = jac * weight[:, None]
    rhs = target * weight
    step = torch.zeros_like(lower)
    free = torch.ones_like(lower, dtype=torch.bool)
    damp = (0.009 ** 2) * torch.eye(6, device=jac.device, dtype=jac.dtype)
    for _ in range(3):
        active = j * free[:, None, :]
        error = rhs - (j @ step.unsqueeze(-1)).squeeze(-1)
        correction = torch.linalg.solve(active @ active.transpose(1, 2) + damp, error.unsqueeze(-1))
        proposal = step + (active.transpose(1, 2) @ correction).squeeze(-1)
        step = proposal.clamp(lower, upper)
        free = free & (proposal == step)
    return step


def reach(expert, env, action):
    robot = env.scene["robot"]
    idx = expert.order[expert._row, expert.index]
    q = robot.data.joint_pos[:, expert._arm_ids]
    lower = expert._limits[..., 0] - q
    upper = expert._limits[..., 1] - q
    permitted = (expert.phase == 5) & expert._cup[idx] & ~expert.env_done
    permitted &= ~expert._retract & (expert.debug_place_terms[:, 3] == 0)
    permitted &= (lower[:, 3] > -0.05) & (expert.debug_place_terms[:, 0] > 0.003)
    jac = robot.root_physx_view.get_jacobians()[:, expert._jac_id, :, expert._arm_ids]
    delta = (jac @ (action[:, :7] - q).unsqueeze(-1)).squeeze(-1)
    # Control at the held cup base. Rotation of the wrist also translates the base.
    hand = robot.data.body_link_pose_w[:, expert._hand_id, :3]
    arm = expert._positions()[expert._row, idx] - hand
    base = jac[:, :3] + torch.linalg.cross(jac[:, 3:], arm[:, :, None], dim=1)
    goal = expert.debug_release_error.clone()
    goal[:, :2] *= 0.60
    goal[:, 2] = (goal[:, 2] * 0.35).clamp(-0.006, 0.0)
    target = torch.cat((goal, delta[:, 3:]), dim=1)
    step = bounded_step(torch.cat((base, jac[:, 3:]), dim=1), target,
                        lower.clamp_min(-0.22), upper.clamp_max(0.22))
    arm_cmd = torch.where(permitted[:, None], q + step, action[:, :7])
    return torch.cat((arm_cmd, action[:, 7:]), dim=1)
