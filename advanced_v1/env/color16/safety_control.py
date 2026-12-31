"""Architectural closed-loop control modules for Color16 V1 (100% Pure-RGB + Proprioception, Zero GT).

Provides three reusable, modular building blocks:
1. `build_pure_rgb_obstacles`: builds 3D cylinder obstacle map purely from RGB detections & confirmed placements.
2. `KinematicSafetyFilter`: Control-Barrier-Function (CBF) minimum-norm vertical safety filter using
   the robot's own analytical Jacobian (zero simulator object GT). Transparent inside the active goal cone;
   smoothly buoys transit trajectories over non-active neighboring cups, tall bowl stacks, and basket walls.
3. `TemporalEnsembleBuffer`: receding-horizon exponential temporal ensembling for arm joints (0..6) with
   crisp latest-chunk gripper command (dim 7), unifying long-chunk smoothness with short-horizon closed-loop feedback.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable

import numpy as np

from color16.layout import BINS, L, SLOTS


@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    radius: float
    top_z: float
    tag: str = ""


def build_pure_rgb_obstacles(
    targets: Iterable,
    *,
    active_uid: str | None,
    placed: dict[str, list[str]],
    active_slot: str | None = None,
) -> list[Obstacle]:
    """Build 3D obstacle cylinders strictly from pure-RGB tabletop detections and confirmed slots."""
    obstacles: list[Obstacle] = []
    for t in targets:
        if active_uid is not None and t.uid == active_uid:
            continue
        if t.kind == "cup":
            obstacles.append(Obstacle(t.est_x, t.est_y, radius=0.048, top_z=L.TABLE_Z + 0.095, tag=t.uid))
        else:
            obstacles.append(Obstacle(t.est_x, t.est_y, radius=0.068, top_z=L.TABLE_Z + t.est_height, tag=t.uid))

    # Already-placed basket items (known purely from controller state + fixed SLOTS).
    for color, slots in placed.items():
        if not slots:
            continue
        if color in ("black", "gray"):
            slot_name = f"slot/{color}/0"
            if slot_name == active_slot or slot_name not in SLOTS:
                continue
            sx, sy = SLOTS[slot_name]
            top_z = L.BASKET_FLOOR_Z + 0.055 + max(0, len(slots) - 1) * L.BOWL_STACK_STEP
            obstacles.append(Obstacle(sx, sy, radius=0.068, top_z=top_z, tag=f"placed_{color}"))
        else:
            for slot_name in slots:
                if slot_name == active_slot or slot_name not in SLOTS:
                    continue
                sx, sy = SLOTS[slot_name]
                obstacles.append(Obstacle(sx, sy, radius=0.045, top_z=L.BASKET_FLOOR_Z + 0.095, tag=f"placed_{slot_name}"))
    return obstacles


@dataclass
class SafetyConfig:
    """Kinematic CBF safety envelope parameters (meters / radians)."""

    holding_only: bool = True           # Guard loaded transit only; never fight empty close-range pick descent
    access_radius_m: float = 0.115      # Transparent pass-through cone around active target/slot
    gripper_radius_m: float = 0.045     # Franka finger half-envelope
    xy_margin_m: float = 0.020          # Extra horizontal buffer around non-active obstacles
    empty_z_offset_m: float = 0.125     # panda_hand origin above fingertips (~0.105 m) + 2 cm safety
    holding_z_offset_m: float = 0.175   # panda_hand origin above held bowl/cup bottom + 1.5 cm safety
    cbf_gain: float = 0.60              # Smooth barrier lift gain
    max_dz_step_m: float = 0.022        # Max vertical lift per 30 Hz step
    max_dq_rad: float = 0.032           # Max per-joint correction per step
    damping: float = 0.02               # DLS damping for J_z pseudoinverse
    goal_exclusion_m: float = 0.075     # Ignore obstacles whose centers overlap the active goal


class KinematicSafetyFilter:
    """Minimum-norm vertical CBF safety filter protecting non-active obstacles during transit."""

    def __init__(self, cfg: SafetyConfig | None = None) -> None:
        self.cfg = cfg or SafetyConfig()
        self.interventions: int = 0

    def reset(self) -> None:
        self.interventions = 0

    def filter_action(
        self,
        ee_xyz: tuple[float, float, float] | np.ndarray,
        jac_pos_3x7: np.ndarray,
        q_curr_7: np.ndarray,
        action_8: np.ndarray,
        obstacles: list[Obstacle],
        goal_xy: tuple[float, float] | None,
        *,
        is_holding: bool,
    ) -> tuple[np.ndarray, bool, float]:
        """Filter an 8-DoF joint action `(q_cmd[0:7], grip_cmd)` to prevent non-active transit collisions.

        Returns `(safe_action_8, intervened, max_z_violation_m)`.
        """
        out = np.asarray(action_8, dtype=np.float64).copy()
        if not obstacles or (self.cfg.holding_only and not is_holding):
            return out.astype(np.float32), False, 0.0

        ee = np.asarray(ee_xyz, dtype=np.float64)
        J = np.asarray(jac_pos_3x7, dtype=np.float64)
        q_curr = np.asarray(q_curr_7, dtype=np.float64)
        dq_cmd = out[:7] - q_curr
        ee_pred = ee + J @ dq_cmd

        # 1. Completely transparent once inside the active goal's vertical access cone.
        if goal_xy is not None:
            if math.hypot(ee_pred[0] - goal_xy[0], ee_pred[1] - goal_xy[1]) <= self.cfg.access_radius_m:
                return out.astype(np.float32), False, 0.0

        # 2. Compute tightest required safe Z across all non-active obstacles under the predicted XY path.
        z_offset = self.cfg.holding_z_offset_m if is_holding else self.cfg.empty_z_offset_m
        max_violation = 0.0
        for obs in obstacles:
            if goal_xy is not None and math.hypot(obs.x - goal_xy[0], obs.y - goal_xy[1]) < self.cfg.goal_exclusion_m:
                continue
            d_xy = math.hypot(ee_pred[0] - obs.x, ee_pred[1] - obs.y)
            safe_r = obs.radius + self.cfg.gripper_radius_m + self.cfg.xy_margin_m
            if d_xy < safe_r:
                # Smooth cosine taper near outer boundary of safe_r to avoid discontinuous jumps.
                prox = min(1.0, (safe_r - d_xy) / max(self.cfg.xy_margin_m, 1e-4))
                z_req = obs.top_z + z_offset
                viol = prox * max(0.0, z_req - float(ee_pred[2]))
                if viol > max_violation:
                    max_violation = viol

        if max_violation <= 1e-4:
            return out.astype(np.float32), False, 0.0

        # 3. Minimum-norm DLS vertical lift along J_z (leaves horizontal motion & gripper untouched).
        dz = min(self.cfg.cbf_gain * max_violation, self.cfg.max_dz_step_m)
        Jz = J[2, :]  # (7,)
        denom = float(Jz @ Jz) + self.cfg.damping * self.cfg.damping
        dq_safe = (dz / denom) * Jz
        max_abs = float(np.max(np.abs(dq_safe)))
        if max_abs > self.cfg.max_dq_rad:
            dq_safe = dq_safe * (self.cfg.max_dq_rad / max_abs)

        out[:7] = out[:7] + dq_safe
        self.interventions += 1
        return out.astype(np.float32), True, float(max_violation)


class RimServo:
    """Bounded residual for open-gripper descent. Target comes from the locked RGB pick."""
    def __init__(self):
        self.uid = None
        self.side = None
        self.count = 0

    def correct(self, target, xyz, quat, jac, q, command, opening, limits, *, rim_offset=None, project_step=False):
        if target.uid != self.uid:
            self.uid, self.side, self.count = target.uid, None, 0
        if opening < .045 or command[7] <= 0:
            return command, None
        cup = target.kind == "cup"
        z_grasp = L.TABLE_Z + (.173 if cup else .137 + target.est_level * L.BOWL_STACK_STEP)
        if not -.005 <= xyz[2] - z_grasp <= .105:
            return command, None
        if cup:
            from color16.closed_loop import unproject_to_z
            # Cup masks include the upper wall, below the physical rim.
            center = unproject_to_z(target.u, target.v, L.TABLE_Z + .062)
        else:
            center = (target.est_x, target.est_y)
            if rim_offset is not None:
                center = center + rim_offset
        delta = np.asarray(xyz[:2]) - center
        radius = .033 if cup else .057
        if np.linalg.norm(delta) > radius + .060:
            return command, None
        w, x, y, z = quat
        axis = np.array([2*(x*y-w*z), 1-2*(x*x+z*z)])
        norm = np.linalg.norm(axis)
        if norm < .94 or 1-2*(x*x+y*y) > -.94:
            return command, None
        axis /= norm
        # Keep the policy's pinch side, even if the wrist jitters near the centerline.
        lateral = float(delta @ axis)
        if self.side is None:
            if abs(lateral) < .012:
                return command, None
            self.side = np.sign(lateral)
        error = self.side * radius * axis - delta
        distance = np.linalg.norm(error)
        # Pi0.5 commands absolute joints. Adding a small correction to each
        # command can still take the open fingers farther away from the rim.
        J = np.asarray(jac, dtype=float)
        motion = J[:2] @ (command[:7] - q)
        predicted = error - motion
        project = (project_step and not cup and target.est_level >= 2 and rim_offset is not None
                   and abs(J[2] @ (command[:7]-q)) <= .035
                   and np.linalg.norm(predicted) >= max(.012, distance - .002))
        residual = np.zeros(6)
        if project:
            # Keep useful approaches. Constrain only a diverging or stalled
            # lateral step with a wrist-verified center, never change grip.
            if distance >= .065:
                return command, None
            goal = error * min(.28, .005 / max(distance, 1e-9))
            residual[:2] = goal - motion
            if np.linalg.norm(residual[:2]) > .045:
                return command, None
        else:
            if not .012 < distance < .065 or predicted @ error <= 0 or np.linalg.norm(predicted) < .012:
                return command, None
            residual[:2] = error * min(.28, .006 / distance)
        dq = J.T @ np.linalg.solve(J @ J.T + .02**2 * np.eye(6), residual)
        bound = .10 if project else .018
        dq *= min(1., bound / max(1e-9, np.max(np.abs(dq))))
        new_q = command[:7] + dq
        change = J @ dq
        if (not np.isfinite(new_q).all() or np.any(new_q < limits[:, 0]) or np.any(new_q > limits[:, 1])
                or abs(change[2]) > .001 or np.linalg.norm(change[3:]) > .003
                or np.linalg.norm(predicted-change[:2]) >= np.linalg.norm(predicted)):
            return command, None
        after = motion + change[:2]
        if project and (np.linalg.norm(after) > .0061 or np.linalg.norm(error-after) > max(distance, .012)):
            return command, None
        out = command.copy()
        out[:7] = new_q
        self.count += 1
        info = dict(error_mm=round(float(distance)*1000, 2),
                    correction_mm=round(float(np.linalg.norm(change[:2]))*1000, 2),
                    sample=self.count)
        if project:
            info.update(projected_step_mm=round(float(np.linalg.norm(after))*1000, 2),
                        proposed_error_mm=round(float(np.linalg.norm(predicted))*1000, 2),
                        projected_error_mm=round(float(np.linalg.norm(error-after))*1000, 2))
        return out, info


class ReleaseDamper:
    """Damp measured approach motion near the final support height, before release."""

    def __init__(self):
        self.previous = None

    def update(self, step, cue, xyz, width, jac, q, command, limits, protected=False):
        pos = np.asarray(xyz, dtype=float)
        previous = self.previous
        self.previous = (step, cue, pos.copy())
        if (previous is None or previous[0] != step-1 or previous[1] is not cue
                or protected or not .002 < width < .025):
            return command, None
        _, color, _ = cue.slot.split("/")
        height = .173 if color in ("orange", "white") else .137 + cue.level * L.BOWL_STACK_STEP
        dz = pos[2] - L.BASKET_FLOOR_Z - height
        if not -.006 <= dz <= .030 or math.dist(pos[:2], SLOTS[cue.slot]) > .105:
            return command, None
        velocity = pos - previous[2]
        speed = np.linalg.norm(velocity)
        info = dict(speed_mm=round(float(speed)*1000, 2), dz_mm=round(float(dz)*1000, 2),
                    opening=bool(command[7] > 0), correction_mm=0.)
        # Expert release displacement was <=2.3 mm/frame. Keep slow moves,
        # retreat and any braking already commanded by the policy intact.
        if not .003 < speed < .035 or velocity[2] > .001:
            return command, info
        J = np.asarray(jac, dtype=float)
        motion = J[:3] @ (command[:7] - q)
        direction = velocity / speed
        along = motion @ direction
        magnitude = min(.004, .5 * (speed - .003), along)
        if magnitude <= 0:
            return command, info
        residual = np.zeros(6)
        residual[:3] = -direction * magnitude
        dq = J.T @ np.linalg.solve(J @ J.T + .02**2 * np.eye(6), residual)
        dq *= min(1., .015 / max(1e-9, np.max(np.abs(dq))))
        new_q = command[:7] + dq
        change = J @ dq
        if (not np.isfinite(new_q).all() or np.any(new_q < limits[:, 0]) or np.any(new_q > limits[:, 1])
                or np.linalg.norm(change[3:]) > .003 or change[2] < -.0001
                or np.linalg.norm(motion + change[:3]) >= np.linalg.norm(motion)):
            return command, info
        out = command.copy()
        out[:7] = new_q
        info["correction_mm"] = round(float(np.linalg.norm(change[:3]))*1000, 2)
        return out, info


class TemporalEnsembleBuffer:
    """Receding-horizon exponential temporal ensembling for overlapping VLA action chunks.

    - Arm joints (0..6): smooth exponentially-weighted blend of all overlapping active chunks
      (`w = exp(-decay * age_steps)` so fresher visual chunks dominate while preserving C1 smoothness).
    - Gripper (dim 7): crisp command from the most recent chunk (avoids averaging +1/-1 to 0).
    """

    def __init__(self, *, query_stride: int = 12, decay: float = 0.03) -> None:
        if query_stride < 1:
            raise ValueError("query_stride must be >= 1")
        self.query_stride = int(query_stride)
        self.decay = float(decay)
        self.reset()

    def reset(self) -> None:
        self._step: int = 0
        self._last_query: int = -10**9
        self._chunks: list[tuple[int, np.ndarray]] = []  # (start_step, chunk[T, 8])

    def step(self, predict_chunk_fn: Callable[[], np.ndarray]) -> np.ndarray:
        """Return one blended 8-DoF action for the current step, querying a new chunk every `query_stride` steps."""
        t = self._step
        # Drop expired chunks first.
        self._chunks = [(s, c) for s, c in self._chunks if t - s < len(c)]
        if not self._chunks or (t - self._last_query) >= self.query_stride:
            chunk = np.asarray(predict_chunk_fn(), dtype=np.float64)
            if chunk.ndim != 2 or chunk.shape[1] != 8 or len(chunk) == 0:
                raise ValueError(f"Expected chunk shape (T, 8), got {chunk.shape}")
            self._chunks.append((t, chunk))
            self._last_query = t

        weights = []
        arm_preds = []
        for start_t, chunk in self._chunks:
            age = t - start_t
            weights.append(math.exp(-self.decay * age))
            arm_preds.append(chunk[age, :7])

        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        arm_blended = np.sum(w[:, None] * np.stack(arm_preds, axis=0), axis=0)

        # Latest chunk provides crisp discrete gripper command.
        latest_start, latest_chunk = self._chunks[-1]
        grip = float(latest_chunk[t - latest_start, 7])

        self._step += 1
        return np.concatenate([arm_blended, [grip]]).astype(np.float32)
