"""Bitmask Dynamic Programming (DP) clearing-order planner for cluttered tabletop manipulation.

Given N remaining target objects with 2D positions and heights, solves:
    V(S) = min_{i in S} [ c(i | S) + V(S \\ {i}) ]
in O(N * 2^N) (< 5 ms for N <= 12) so the robot always clears taller / occluding /
outermost objects first and dynamically reroutes if an object repeatedly fails to grasp.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scripts.sadp.subtask_done_head import OBJ_NAME_TO_INSTR, objects_to_atomic_instructions

# Nominal physical object heights (meters) for occlusion / tall-neighbor weighting
DEFAULT_OBJECT_HEIGHTS: dict[str, float] = {
    "white_cup": 0.095,
    "orange_cup": 0.095,
    "bowl_1": 0.055,
    "bowl_2": 0.055,
    "plate": 0.025,
    "fork": 0.015,
    "knife": 0.015,
    "chopstick": 0.012,
    "chopsticks": 0.012,
    "trash": 0.030,
}


@dataclass(frozen=True)
class SceneObject:
    """Minimal geometric state of a tabletop target used by the DP planner."""

    name: str
    x: float
    y: float
    height: float
    has_trash: bool = False
    fail_count: int = 0
    instruction: str | None = None


class BitmaskDPPlanner:
    """Exact Bitmask DP planner that minimizes total occlusion & collision risk."""

    def __init__(
        self,
        robot_xy: tuple[float, float] = (7.0, 2.4),
        front_cam_xy: tuple[float, float] = (7.05, 4.78),
        safe_radius: float = 0.16,
        reach_soft_limit: float = 0.66,
        tall_block_weight: float = 3.5,
        same_block_weight: float = 1.2,
        short_block_weight: float = 0.3,
        front_occlusion_weight: float = 0.35,
        arm_block_weight: float = 0.25,
        height_priority_bonus: float = 0.40,
        fail_penalty: float = 0.60,
        dirty_first_bonus: float = 0.50,
    ) -> None:
        self.robot_xy = robot_xy
        self.front_cam_xy = front_cam_xy
        self.safe_radius = safe_radius
        self.reach_soft_limit = reach_soft_limit
        self.tall_block_weight = tall_block_weight
        self.same_block_weight = same_block_weight
        self.short_block_weight = short_block_weight
        self.front_occlusion_weight = front_occlusion_weight
        self.arm_block_weight = arm_block_weight
        self.height_priority_bonus = height_priority_bonus
        self.fail_penalty = fail_penalty
        self.dirty_first_bonus = dirty_first_bonus

    def step_cost(self, idx: int, mask: int, objects: list[SceneObject]) -> float:
        """Grasp difficulty / collision cost c(i | S) for picking object `idx` given remaining `mask`."""
        oi = objects[idx]
        cost = 0.0

        # 1. Neighbor clearance & taller-object blocking (convex in crowding so DP peels outer objects first)
        block_sum = 0.0
        for j, oj in enumerate(objects):
            if j == idx or not (mask & (1 << j)):
                continue
            dx = oi.x - oj.x
            dy = oi.y - oj.y
            dist = math.hypot(dx, dy)
            if dist < self.safe_radius:
                overlap = (self.safe_radius - dist) / self.safe_radius
                dh = oj.height - oi.height
                if dh > 0.015:
                    w = self.tall_block_weight
                elif dh >= -0.015:
                    w = self.same_block_weight
                else:
                    w = self.short_block_weight
                block_sum += w * overlap

            # 2a. Front-camera line-of-sight occlusion:
            #     FRONT_POSITION is at y=4.78 looking toward -y (table at y~2.9), so a taller
            #     object `oj` with larger y (oj.y > oi.y) sits between the front camera and `oi`.
            if oj.height > oi.height + 0.015 and abs(dx) < 0.075:
                dy_cam = oj.y - oi.y if self.front_cam_xy[1] > oi.y else oi.y - oj.y
                if 0.0 < dy_cam < 0.25:
                    cost += self.front_occlusion_weight
                # 2b. Robot-arm approach blocking:
                #     ROBOT_POSITION is at y=2.4 reaching toward +y, so a taller `oj` between
                #     the robot base and `oi` risks forearm/wrist sweep collisions.
                dy_arm = oi.y - oj.y if self.robot_xy[1] < oi.y else oj.y - oi.y
                if 0.0 < dy_arm < 0.25:
                    cost += self.arm_block_weight
        cost += block_sum + 0.5 * block_sum * block_sum

        # 3. Ordering preferences weighted by `rem = mask.bit_count()` (Smith's rule:
        #    a term independent of `mask` cancels across permutations, whereas multiplying by
        #    remaining count strictly prioritizes picking tall/dirty objects earlier & deferring failures)
        rem = mask.bit_count()
        cost -= self.height_priority_bonus * oi.height * rem

        # 4. Workspace reachability soft penalty
        reach = math.hypot(oi.x - self.robot_xy[0], oi.y - self.robot_xy[1])
        if reach > self.reach_soft_limit:
            cost += 1.5 * (reach - self.reach_soft_limit) * rem

        # 5. Dirty bowl priority (empty trash into bin first so it becomes bottom bowl in basket)
        if oi.has_trash:
            cost -= self.dirty_first_bonus * rem

        # 5b. Mild tie-breaker: prefer `bowl_1` before `bowl_2` when unoccluded (matches training stack order)
        if oi.name == "bowl_1":
            cost -= 0.08 * rem

        # 6. Dynamic failure rerouting: defer objects that just failed to grasp
        if oi.fail_count > 0:
            cost += self.fail_penalty * oi.fail_count * rem

        return cost

    def plan_order(self, objects: list[SceneObject]) -> list[int]:
        """Return globally optimal clearing order (indices into `objects`) via Bitmask DP."""
        n = len(objects)
        if n <= 1:
            return list(range(n))
        # Fallback to greedy if N > 14 (2^14 = 16384 states)
        if n > 14:
            return self._plan_greedy(objects)

        full_mask = (1 << n) - 1
        dp = [math.inf] * (1 << n)
        choice = [-1] * (1 << n)
        dp[0] = 0.0

        for mask in range(1, full_mask + 1):
            best_val = math.inf
            best_i = -1
            m = mask
            while m:
                lsb = m & -m
                i = lsb.bit_length() - 1
                m ^= lsb
                val = self.step_cost(i, mask, objects) + dp[mask ^ lsb]
                if val < best_val:
                    best_val = val
                    best_i = i
            dp[mask] = best_val
            choice[mask] = best_i

        order: list[int] = []
        mask = full_mask
        while mask:
            i = choice[mask]
            order.append(i)
            mask ^= 1 << i
        return order

    def _plan_greedy(self, objects: list[SceneObject]) -> list[int]:
        n = len(objects)
        mask = (1 << n) - 1
        order: list[int] = []
        while mask:
            best_i = min(
                (i for i in range(n) if mask & (1 << i)),
                key=lambda i: self.step_cost(i, mask, objects),
            )
            order.append(best_i)
            mask ^= 1 << best_i
        return order

    def plan_from_env(
        self,
        env,
        env_id: int,
        target_names: tuple[str, ...] | list[str],
        fail_counts: dict[str, int] | None = None,
        *,
        use_stack: bool = True,
        stackable_objs: tuple[str, ...] = ("bowl_2",),
    ) -> list[str]:
        """Extract local XY poses from an Isaac Lab env and return optimal atomic instruction queue."""
        fail_counts = fail_counts or {}
        origin = env.scene.env_origins[env_id]
        ox, oy = float(origin[0].item()), float(origin[1].item())
        scene_objs: list[SceneObject] = []
        for name in target_names:
            pos = env.scene[name].data.root_pos_w[env_id]
            lx = float(pos[0].item()) - ox
            ly = float(pos[1].item()) - oy
            scene_objs.append(
                SceneObject(
                    name=name,
                    x=lx,
                    y=ly,
                    height=DEFAULT_OBJECT_HEIGHTS.get(name, 0.05),
                    fail_count=fail_counts.get(name, 0),
                    instruction=OBJ_NAME_TO_INSTR.get(name),
                )
            )
        order = self.plan_order(scene_objs)
        return objects_to_atomic_instructions(
            [scene_objs[i].name for i in order],
            use_stack=use_stack,
            stackable_objs=stackable_objs,
        )
