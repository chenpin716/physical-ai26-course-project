"""Use the Color16 reset with a distinct frozen layout in each environment."""

from color16.scene import Reset, NAMES, base, template


class PlannedReset(Reset):
    layouts = None

    def __call__(self, env, env_ids):
        import torch

        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        poses = []
        for e in env_ids.tolist():
            layout = self.layouts[e]
            env.color_layouts[e] = layout
            poses.append(layout.poses())
        for i, uid in enumerate(NAMES):
            obj = env.scene[uid]
            state = obj.data.default_root_state[env_ids].clone()
            (_, offset, bottom) = base._bounds(template(uid))
            for row, targets in enumerate(poses):
                if uid in targets:
                    x, y, z, _ = targets[uid]
                    state[row, :3] = state.new_tensor(
                        (x - offset[0], y - offset[1], z - bottom + 0.002)
                    )
                else:
                    state[row, :3] = state.new_tensor(
                        (8.7, 2.5 + 0.16 * i, 0.008 - bottom)
                    )
            state[:, :3] += env.scene.env_origins[env_ids]
            obj.write_root_pose_to_sim(state[:, :7], env_ids=env_ids)
            obj.write_root_velocity_to_sim(state[:, 7:] * 0, env_ids=env_ids)
