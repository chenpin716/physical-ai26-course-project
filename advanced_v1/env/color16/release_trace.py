"""Single-lane simulator diagnostics. No data from here enters an action or score."""

import numpy as np
import torch


class ReleaseTrace:
    def __init__(self, env, order, limit):
        self.order = tuple(order)
        self.robot = env.scene["robot"]
        self.hand = self.robot.find_bodies("panda_hand")[0][0]
        self.joints = self.robot.find_joints(
            ["panda_finger_joint1", "panda_finger_joint2"], preserve_order=True
        )[0]
        if len(self.joints) != 2:
            raise ValueError("expected both gripper joints")
        self.assets = [env.scene[name] for name in self.order]
        self.steps = []
        self.targets = self.robot.data.joint_pos.new_full((limit, 3), float("nan"))
        # A pre-action snapshot and one final valid frame. No host sync until save.
        self.frames = self.robot.data.joint_pos.new_empty((limit + 1, 9 + len(order) * 7))

    def _capture(self):
        row = self.frames[len(self.steps)]
        row[:7].copy_(self.robot.data.body_link_pose_w[0, self.hand, :7])
        for i, joint in enumerate(self.joints):
            row[7 + i].copy_(self.robot.data.joint_pos[0, joint])
        for i, item in enumerate(self.assets):
            j = 9 + 7 * i
            row[j:j + 3].copy_(item.data.root_pos_w[0])
            row[j + 3:j + 7].copy_(item.data.root_quat_w[0])

    def before_action(self, index, phase, target=None):
        if target is not None:
            self.targets[len(self.steps)].copy_(target)
        self._capture()
        self.steps.append((index, phase))

    def save(self, folder, *, reset=False):
        # The environment auto-resets on truncation. Never mix the next scene into a trace.
        if not reset:
            self._capture()
        count = len(self.steps) + int(not reset)
        data = self.frames[:count].detach().cpu().numpy()
        if not np.isfinite(data).all():
            raise ValueError("nonfinite release observations")
        with (folder / "release_trace.npz").open("xb") as stream:
            np.savez(
                stream, order=np.asarray(self.order), reset=reset,
                actions=np.asarray(self.steps[:count - 1], dtype=np.int32).reshape(-1, 2),
                debug_pose_target=self.targets[:count - 1].cpu().numpy(),
                hand_xyz_wxyz=data[:, :7], finger_joints_m=data[:, 7:9],
                objects_xyz_wxyz=data[:, 9:].reshape(count, len(self.order), 7),
            )
