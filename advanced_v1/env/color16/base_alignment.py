"""Optional floor-bowl descent correction for the isolated simulator expert."""
import torch


def align_step(delta, xy, *, tol=0.0065):
    # Align above the rim before lowering. Keep all requested upward motion.
    error = torch.linalg.vector_norm(xy, dim=1, keepdim=True)
    horizontal = xy * (0.65 / (error / 0.020).clamp_min(1))
    floor = torch.where(error > tol, 0.0, -0.007)
    return torch.cat((horizontal, delta[:, 2:3].maximum(floor), delta[:, 3:]), dim=1)


def correct(expert, env, action):
    idx = expert.order[expert._row, expert.index]
    enabled = (expert.phase == 5) & expert._bowl[idx] & ~expert.env_done
    enabled &= expert.support[expert._row, expert.index] < 0
    enabled &= (expert.debug_place_terms[:, 3] == 0) & ~expert._retract
    robot = env.scene["robot"]
    jac = robot.root_physx_view.get_jacobians()[:, expert._jac_id, :, expert._arm_ids]
    current = robot.data.joint_pos[:, expert._arm_ids]
    pos = expert._positions()[expert._row, idx, :2] - env.scene.env_origins[:, :2]
    xy = expert.slots[expert._row, expert.index] - pos
    # Relax the hold-above-floor gate if Phase 5 has spent >45 steps near the basket
    # (prevents slot/gray/0 elbow-limited stalls at 8-11 mm error).
    tol = torch.where(expert.phase_steps >= 45, 0.011, 0.0055)[:, None]
    delta = (jac @ (action[:, :7] - current).unsqueeze(-1)).squeeze(-1)
    residual = align_step(delta, xy, tol=tol) - delta
    inverse = torch.linalg.solve(jac @ jac.transpose(1, 2) + expert._damping, jac)
    target = action[:, :7] + (inverse.transpose(1, 2) @ residual.unsqueeze(-1)).squeeze(-1)
    target = current + (target - current).clamp(-0.22, 0.22)
    target = target.clamp(expert._limits[..., 0], expert._limits[..., 1])
    arm = torch.where(enabled[:, None], target, action[:, :7])
    return torch.cat((arm, action[:, 7:]), dim=1)
