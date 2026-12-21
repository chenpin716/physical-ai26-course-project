"""State machine for the Franka cutlery-arrangement task."""

from __future__ import annotations

import math

import torch
from isaaclab.utils.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
)

from leisaac.datagen.state_machine.base import StateMachineBase

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
_FORK_NAME = "fork"
_KNIFE_NAME = "knife"
_PLATE_NAME = "plate"
_EE_BODY_NAME = "panda_hand"
_FRANKA_ARM_JOINT_NAMES = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)

_GRIPPER_OPEN = 1.0
_GRIPPER_CLOSE = -1.0

_MAX_CARTESIAN_DELTA = 0.018
_MAX_ROT_DELTA = 0.08
_IK_DLS_LAMBDA = 0.01

_HOVER_Z_OFFSET = 0.15
_GRASP_Z_OFFSET = 0.08
_LIFT_Z_OFFSET = 0.2
_RELEASE_CLEARANCE = 0.008
_RETREAT_HEIGHT = 0.12
_MAX_WRIST_TILT = math.radians(25.0)
_MIN_OBJECT_LIFT = 0.04
_MAX_REST_HEIGHT_ERROR = 0.012
_GRIPPER_DOWN_ROLL_W = math.pi
_GRIPPER_DOWN_PITCH_W = 0.0
_GRIPPER_DOWN_YAW_OFFSET_RANGE = (-0.15, 0.15)
# Grasp yaw bias (rad) on top of the object's world yaw, before the random
# jitter. Cutlery items are elongated, so π/2 closes the fingers across the
# short axis. Per-USD orientation correction lives in env_cfg's
# ``per_object_yaw_offset``.
_GRASP_YAW_OFFSET: float = math.pi / 2.0
# Horizontal retreat (m) toward the robot base applied to approach + grasp
# targets. Per-object so each cutlery item can be tuned independently
# (e.g. knife may grab better with no retreat than fork).
_GRASP_RETREAT_PER_OBJECT: dict[str, float] = {
    "fork": 0.025,
    "knife": 0.025,
}

_PLACE_OFFSET = 0.12
_PLACE_HALF_SIZE = 0.05

_FRANKA_REST_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -math.pi / 4.0,
    "panda_joint3": 0.0,
    "panda_joint4": -3.0 * math.pi / 4.0,
    "panda_joint5": 0.0,
    "panda_joint6": math.pi / 2.0,
    "panda_joint7": math.pi / 4.0,
    "panda_finger_joint1": 0.04,
    "panda_finger_joint2": 0.04,
}

# Arrange the knife at +X and the fork at -X relative to the plate.
_PICK_ORDER = (_KNIFE_NAME, _FORK_NAME)
_PLACE_X_SIGNS = (+1.0, -1.0)

_PHASE_DURATIONS_PER_OBJECT = (180, 130, 20, 135, 145, 45, 20, 50)
_PHASES_PER_OBJECT = len(_PHASE_DURATIONS_PER_OBJECT)


def _constant_gripper(num_envs: int, device: torch.device, value: float) -> torch.Tensor:
    return torch.full((num_envs, 1), value, device=device)


def _clamp_delta(delta: torch.Tensor, max_norm: float = _MAX_CARTESIAN_DELTA) -> torch.Tensor:
    norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return delta * scale


def _shortest_quat(quat: torch.Tensor) -> torch.Tensor:
    return torch.where(quat[:, 0:1] < 0.0, -quat, quat)


def _retreat_xy_toward(
    target_pos_w: torch.Tensor,
    anchor_pos_w: torch.Tensor,
    distance: float,
) -> torch.Tensor:
    """Pull ``target_pos_w`` xy toward ``anchor_pos_w`` by ``distance`` metres."""
    out = target_pos_w.clone()
    delta_xy = out[:, :2] - anchor_pos_w[:, :2]
    norm = torch.linalg.norm(delta_xy, dim=-1, keepdim=True).clamp_min(1e-6)
    out[:, :2] -= distance * (delta_xy / norm)
    return out


def _yaw_from_quat_wxyz(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Yaw (rotation about world z) from a (w, x, y, z) quaternion."""
    w, x, y, z = quat_wxyz[:, 0], quat_wxyz[:, 1], quat_wxyz[:, 2], quat_wxyz[:, 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def _find_body_index(robot, body_name: str) -> int:
    if hasattr(robot, "find_bodies"):
        body_ids, _ = robot.find_bodies(body_name)
        if len(body_ids) > 0:
            return int(body_ids[0])

    body_names = getattr(robot.data, "body_names", None)
    if body_names is not None and body_name in body_names:
        return body_names.index(body_name)

    return -1


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class CutleryArrangementStateMachine(StateMachineBase):
    """Scripted Franka policy for arranging cutlery around a plate.

    Places the knife on the +X side of the plate, then the fork on the -X side.

    Each object goes through 8 phases:

    0. Move above object
    1. Approach down to object
    2. Close gripper to grasp
    3. Lift object upward
    4. Move above target position (beside plate)
    5. Lower while holding the utensil
    6. Open the gripper at the placement height
    7. Retreat upward

    The action vector is ``[panda_joint1, ..., panda_joint7, gripper]``.
    """

    MAX_STEPS: int = len(_PICK_ORDER) * sum(_PHASE_DURATIONS_PER_OBJECT) + 100

    def __init__(self) -> None:
        self._step_count: int = 0
        self._episode_done: bool = False
        self._ee_body_idx: int = -1
        self._jacobi_body_idx: int = -1
        self._arm_joint_ids: list[int] = []
        self._jacobi_joint_ids: list[int] = []
        self._rest_joint_pos: torch.Tensor | None = None
        self._rest_ee_pos_w: torch.Tensor | None = None
        self._phase_origin_w: torch.Tensor | None = None
        self._grasp_pos_w: torch.Tensor | None = None
        self._release_pos_w: torch.Tensor | None = None
        self._rest_height_w: dict[str, torch.Tensor] = {}
        self._peak_height_w: dict[str, torch.Tensor] = {}
        self._motion_valid: torch.Tensor | None = None
        self._gripper_down_yaw_w: torch.Tensor | None = None
        self._gripper_down_yaw_offset_w: torch.Tensor | None = None
        self._ik_lambda_eye: torch.Tensor | None = None
        self._current_object_idx: int = 0
        self._event: int = 0
        self._events_dt: list[int] = list(_PHASE_DURATIONS_PER_OBJECT) * len(_PICK_ORDER)

    # ------------------------------------------------------------------
    # StateMachineBase interface
    # ------------------------------------------------------------------

    def setup(self, env) -> None:
        robot = env.scene["robot"]
        self._ee_body_idx = _find_body_index(robot, _EE_BODY_NAME)
        joint_names = list(robot.data.joint_names)
        missing = [j for j in _FRANKA_ARM_JOINT_NAMES if j not in joint_names]
        if missing:
            raise ValueError(f"Missing Franka joints {missing} in {joint_names}")
        self._arm_joint_ids = [joint_names.index(j) for j in _FRANKA_ARM_JOINT_NAMES]

        if self._ee_body_idx < 0:
            raise ValueError(f"Could not find body '{_EE_BODY_NAME}' in Franka.")
        if robot.is_fixed_base:
            self._jacobi_body_idx = self._ee_body_idx - 1
            self._jacobi_joint_ids = self._arm_joint_ids
        else:
            self._jacobi_body_idx = self._ee_body_idx
            self._jacobi_joint_ids = [jid + 6 for jid in self._arm_joint_ids]

        self._rest_joint_pos = torch.zeros(env.num_envs, len(joint_names), device=env.device)
        for idx, name in enumerate(joint_names):
            if name in _FRANKA_REST_JOINT_POS:
                self._rest_joint_pos[:, idx] = _FRANKA_REST_JOINT_POS[name]

        robot.write_joint_state_to_sim(
            position=self._rest_joint_pos,
            velocity=torch.zeros_like(self._rest_joint_pos),
        )
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        self._rest_ee_pos_w = self._ee_pos_w(robot).clone()

    def success_mask(self, env) -> torch.Tensor:
        """(num_envs,) bool: which envs completed the task."""
        plate_pos = env.scene[_PLATE_NAME].data.root_pos_w
        done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        if not self.is_episode_done or self._motion_valid is None or len(self._rest_height_w) != len(_PICK_ORDER):
            return done

        done = self._motion_valid & self._check_motion(env)
        for name, side in zip(_PICK_ORDER, _PLACE_X_SIGNS, strict=True):
            pos = env.scene[name].data.root_pos_w
            delta_xy = pos[:, :2] - plate_pos[:, :2]
            delta_xy[:, 0] -= side * _PLACE_OFFSET
            rest_height = self._rest_height_w[name]
            done &= (delta_xy.abs() <= _PLACE_HALF_SIZE).all(dim=1)
            done &= (pos[:, 2] - rest_height).abs() <= _MAX_REST_HEIGHT_ERROR
            done &= self._peak_height_w[name] - rest_height >= _MIN_OBJECT_LIFT
        return done

    def check_success(self, env) -> bool:
        """True when every env completed the task."""
        return bool(self.success_mask(env).all().item())

    def pre_step(self, env) -> None:
        motion_valid = self._check_motion(env)
        if self._motion_valid is None:
            self._motion_valid = motion_valid
        else:
            self._motion_valid &= motion_valid

    def _check_motion(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        joint_pos = self._arm_joint_pos(robot)
        joint_limits = robot.data.joint_pos_limits[:, self._arm_joint_ids]
        joint_speed = robot.data.joint_vel[:, self._arm_joint_ids].abs()
        speed_limits = robot.data.joint_vel_limits[:, self._arm_joint_ids]
        within_joint_limits = (
            (joint_pos >= joint_limits[..., 0] - 0.001)
            & (joint_pos <= joint_limits[..., 1] + 0.001)
            & (joint_speed <= speed_limits * 1.02)
        ).all(dim=1)

        # Allow the hand to turn toward the work surface during the first hover.
        if self._event == 0:
            return within_joint_limits
        hand_quat = self._ee_quat_w(robot)
        hand_axis = torch.zeros_like(hand_quat[:, :3])
        hand_axis[:, 2] = 1.0
        hand_z_w = quat_apply(hand_quat, hand_axis)[:, 2]
        return within_joint_limits & (hand_z_w <= -math.cos(_MAX_WRIST_TILT))

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]

        obj_name = _PICK_ORDER[self._current_object_idx]
        obj = env.scene[obj_name].data
        obj_pos_w = obj.root_pos_w
        obj_quat_w = obj.root_quat_w
        phase = self._event % _PHASES_PER_OBJECT
        if self._step_count == 0:
            self._phase_origin_w = self._ee_pos_w(robot).clone()

        target_quat_w = self._gripper_down_quat_w(
            obj_quat_w,
            obj_name,
            env.num_envs,
            env.device,
            obj_quat_w.dtype,
            yaw_offset=_GRASP_YAW_OFFSET,
        )

        if phase == 0:
            target_pos_w = obj_pos_w.clone()
            target_pos_w[:, 2] += _HOVER_Z_OFFSET
        elif phase <= 3:
            if phase == 1 and self._step_count == 0:
                self._rest_height_w[obj_name] = obj_pos_w[:, 2].clone()
                self._peak_height_w[obj_name] = obj_pos_w[:, 2].clone()
                self._grasp_pos_w = _retreat_xy_toward(
                    obj_pos_w, robot.data.root_pos_w, _GRASP_RETREAT_PER_OBJECT[obj_name]
                )
                self._grasp_pos_w[:, 2] += _GRASP_Z_OFFSET
            target_pos_w = self._grasp_pos_w.clone()
            if phase == 3:
                if self._step_count == 0:
                    place_pos_w = env.scene[_PLATE_NAME].data.root_pos_w.clone()
                    place_pos_w[:, 0] += _PLACE_X_SIGNS[self._current_object_idx] * _PLACE_OFFSET
                    place_pos_w[:, 2] = self._rest_height_w[obj_name] + _RELEASE_CLEARANCE
                    # Keep the grasp offset when placing the utensil rather than centering the hand over the target.
                    self._release_pos_w = place_pos_w + self._phase_origin_w - obj_pos_w
                # Lift to a fixed height above the pickup position. The held object follows the hand.
                target_pos_w[:, 2] = self._rest_height_w[obj_name] + _LIFT_Z_OFFSET
        else:
            target_pos_w = self._release_pos_w.clone()
            if phase in (4, 7):
                target_pos_w[:, 2] += _RETREAT_HEIGHT

        if obj_name in self._peak_height_w:
            self._peak_height_w[obj_name] = torch.maximum(self._peak_height_w[obj_name], obj_pos_w[:, 2])
        gripper = _GRIPPER_CLOSE if 2 <= phase <= 5 else _GRIPPER_OPEN
        gripper_cmd = _constant_gripper(env.num_envs, env.device, gripper)

        # Blend from the measured hand pose and leave the last third of each phase for settling.
        alpha = min(self._step_count / max(1, self._events_dt[self._event] * 2 // 3), 1.0)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        target_pos_w = torch.lerp(self._phase_origin_w, target_pos_w, alpha)
        return self._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper_cmd)

    # ------------------------------------------------------------------
    # Timeline
    # ------------------------------------------------------------------

    def advance(self) -> None:
        if self._episode_done:
            return

        self._step_count += 1
        if self._step_count < self._events_dt[self._event]:
            return

        self._event += 1
        self._step_count = 0

        if self._event >= len(self._events_dt):
            self._episode_done = True
            return

        new_obj_idx = self._event // _PHASES_PER_OBJECT
        if new_obj_idx != self._current_object_idx:
            self._current_object_idx = new_obj_idx
            self._gripper_down_yaw_w = None
            self._gripper_down_yaw_offset_w = None

    def reset(self) -> None:
        self._step_count = 0
        self._episode_done = False
        self._event = 0
        self._current_object_idx = 0
        self._phase_origin_w = None
        self._grasp_pos_w = None
        self._release_pos_w = None
        self._rest_height_w.clear()
        self._peak_height_w.clear()
        self._motion_valid = None
        self._gripper_down_yaw_w = None
        self._gripper_down_yaw_offset_w = None

    # ------------------------------------------------------------------
    # IK / control helpers (same as CupStackingStateMachine)
    # ------------------------------------------------------------------

    def _ee_pos_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_pos_w[:, body_idx, :]

    def _ee_quat_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_quat_w[:, body_idx, :]

    def _joint_position_franka_action(
        self,
        env,
        target_pos_w: torch.Tensor,
        target_quat_w: torch.Tensor,
        gripper_cmd: torch.Tensor,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        root_quat_w = robot.data.root_quat_w
        root_quat_inv = quat_inv(root_quat_w)

        target_pos_root = quat_apply(root_quat_inv, target_pos_w - root_pos_w)
        ee_pos_root = quat_apply(root_quat_inv, self._ee_pos_w(robot) - root_pos_w)
        delta_pos_root = _clamp_delta(target_pos_root - ee_pos_root)

        delta_quat_w = _shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))
        delta_rot_w = axis_angle_from_quat(delta_quat_w)
        delta_rot_root = _clamp_delta(quat_apply(root_quat_inv, delta_rot_w), _MAX_ROT_DELTA)

        pose_delta_root = torch.cat([delta_pos_root, delta_rot_root], dim=-1)
        joint_pos_target = self._arm_joint_pos(robot) + self._compute_delta_joint_pos(
            pose_delta_root, self._ee_jacobian_root(robot)
        )
        joint_pos_target = self._clamp_arm_joint_pos(robot, joint_pos_target)
        return torch.cat([joint_pos_target, gripper_cmd], dim=-1)

    def _arm_joint_pos(self, robot) -> torch.Tensor:
        if not self._arm_joint_ids:
            raise RuntimeError("setup() must run before requesting actions.")
        return robot.data.joint_pos[:, self._arm_joint_ids]

    def _ee_jacobian_root(self, robot) -> torch.Tensor:
        if self._jacobi_body_idx < 0 or not self._jacobi_joint_ids:
            raise RuntimeError("setup() must run before requesting actions.")

        jacobian = robot.root_physx_view.get_jacobians()[
            :, self._jacobi_body_idx, :, self._jacobi_joint_ids
        ].clone()
        root_rot_matrix = matrix_from_quat(quat_inv(robot.data.root_quat_w))
        jacobian[:, :3, :] = torch.bmm(root_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(root_rot_matrix, jacobian[:, 3:, :])
        return jacobian

    def _compute_delta_joint_pos(self, pose_delta: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        jacobian_t = torch.transpose(jacobian, dim0=1, dim1=2)
        if (
            self._ik_lambda_eye is None
            or self._ik_lambda_eye.shape[0] != jacobian.shape[1]
            or self._ik_lambda_eye.device != jacobian.device
            or self._ik_lambda_eye.dtype != jacobian.dtype
        ):
            self._ik_lambda_eye = (_IK_DLS_LAMBDA**2) * torch.eye(
                jacobian.shape[1], device=jacobian.device, dtype=jacobian.dtype
            )
        delta_joint_pos = jacobian_t @ torch.linalg.solve(
            jacobian @ jacobian_t + self._ik_lambda_eye, pose_delta.unsqueeze(-1)
        )
        return delta_joint_pos.squeeze(-1)

    def _clamp_arm_joint_pos(self, robot, joint_pos: torch.Tensor) -> torch.Tensor:
        joint_pos_limits = getattr(robot.data, "soft_joint_pos_limits", None)
        if joint_pos_limits is None:
            joint_pos_limits = getattr(robot.data, "joint_pos_limits", None)
        if joint_pos_limits is None:
            return joint_pos
        arm_joint_pos_limits = joint_pos_limits[:, self._arm_joint_ids, :]
        return torch.clamp(joint_pos, arm_joint_pos_limits[..., 0], arm_joint_pos_limits[..., 1])

    def _gripper_down_quat_w(
        self,
        obj_quat_w: torch.Tensor,
        obj_name: str,
        num_envs: int,
        device: torch.device,
        dtype: torch.dtype,
        yaw_offset: float = 0.0,
    ) -> torch.Tensor:
        if self._gripper_down_yaw_w is None or self._gripper_down_yaw_w.shape[0] != num_envs:
            base_yaw = _yaw_from_quat_wxyz(obj_quat_w).to(device=device, dtype=dtype) # gripper aligned with the orientation of the object
            self._gripper_down_yaw_offset_w = torch.empty(num_envs, device=device, dtype=dtype).uniform_(
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[0],
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[1],
            )
            if obj_name == _KNIFE_NAME:
                base_yaw = torch.zeros_like(base_yaw) # fixed direction
            self._gripper_down_yaw_w = (
                base_yaw + yaw_offset + self._gripper_down_yaw_offset_w
            ).clone()

        roll = torch.full((num_envs,), _GRIPPER_DOWN_ROLL_W, device=device, dtype=dtype)
        pitch = torch.full((num_envs,), _GRIPPER_DOWN_PITCH_W, device=device, dtype=dtype)
        yaw = self._gripper_down_yaw_w.to(device=device, dtype=dtype)
        return quat_from_euler_xyz(roll, pitch, yaw)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_episode_done(self) -> bool:
        return self._episode_done

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def task_object_names(self) -> tuple[str, ...]:
        return (_FORK_NAME, _KNIFE_NAME, _PLATE_NAME)
