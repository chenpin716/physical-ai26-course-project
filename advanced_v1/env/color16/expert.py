"""Isolated Color16 motion diagnostic. No scoring, dataset export or policy access."""

from importlib.util import module_from_spec, spec_from_file_location
from types import SimpleNamespace

from color16.controller import KINDS
from color16.demonstration import ASSETS, batch_targets
from color16.layout import BINS, L


def rim_exclusions(angles, handle_yaw, skipped):
    # After rotation to handle-up, the rim normal has y = sin(handle_yaw - angle).
    toward_base = (handle_yaw[:, None] - angles[None, :]).sin() < 0
    filtered = skipped | toward_base
    return filtered.where(~filtered.all(dim=1, keepdim=True), skipped)


def avoid_neighbor(plan, index, angles, handle, skipped, *, floor_guard=False):
    """Keep the opening fingers away from an occupied adjacent destination."""
    cue = plan[index].place
    occupied = {t.place.slot for t in plan[:index]}
    parts = cue.slot.split("/")
    if len(parts) == 3 and parts[1] in ("white", "orange"):
        color, k = parts[1], int(parts[2])
        # Rotating the handle to +Y gives rim normal x = -cos(angle - handle).
        cos_rel = (angles[None, :] - handle[:, None]).cos()
        toward = skipped.new_zeros(skipped.shape)
        if k > 0 and f"slot/{color}/{k - 1}" in occupied:
            toward |= cos_rel >= 0
        if k < 3 and f"slot/{color}/{k + 1}" in occupied:
            toward |= cos_rel <= 0
        if not bool(toward.any()):
            return skipped
    elif cue.slot == "slot/black/0" and (cue.level >= 1 or floor_guard) and "slot/gray/0" in occupied:
        # Bowl release aligns the grasp to the nearest +/- pi/2 axis; keep fingers off +X (toward gray/0).
        toward = angles[None, :].sin() <= 1e-5
    elif cue.slot == "slot/gray/0" and (cue.level >= 1 or floor_guard) and "slot/black/0" in occupied:
        # Mirror guard: keep fingers off -X (toward black/0) when black stack is occupied.
        toward = angles[None, :].sin() >= -1e-5
    else:
        return skipped
    filtered = skipped | toward
    return filtered.where(~filtered.all(dim=1, keepdim=True), skipped)


def cup_descent_ready(ready, cup, xy_speed, steps, timeout):
    # Do not begin descent while traversing the rim at >10 mm per 30 Hz frame.
    return ready & (~cup | (xy_speed <= 0.30) | (steps >= timeout))


def aim_descent_ready(ready, xy_error, xy_speed, steps, timeout, vz=None):
    """Require horizontal alignment (<=8 mm), low XY speed, and settled Z before vertical descent."""
    ok = (xy_error <= 0.008) & (xy_speed <= 0.22)
    if vz is not None:
        ok = ok & (vz.abs() <= 0.14)
    return ready & (ok | (steps >= timeout - 3))


def table_bowl(bowl, source_z):
    return bowl & ((source_z - L.TABLE_Z).abs() < L.BOWL_STACK_STEP / 2)


def wrist_yaw(yaw, current_yaw, wrist, turn, limits):
    """Prefer a parallel pinch if pick or cross-table place lacks wrist room."""
    import math
    import torch

    def margins(goal):
        delta = goal - current_yaw
        pick = wrist - torch.atan2(delta.sin(), delta.cos())
        place = pick - torch.atan2(turn.sin(), turn.cos())
        pick_margin = torch.minimum(pick - limits[..., 0], limits[..., 1] - pick)
        place_margin = torch.minimum(place - limits[..., 0], limits[..., 1] - place)
        return pick_margin, place_margin

    other = yaw + math.pi
    p_pick, p_place = margins(yaw)
    a_pick, a_place = margins(other)
    # Cross-table arm azimuth shifts (J1+J3+J5) can consume up to ~0.45 rad at pick
    # and ~0.85 rad at place; prefer the parallel pinch with larger worst-case margin.
    tight = (p_pick < 0.45) | (p_place < 0.85)
    alt_safe = (a_pick > 0.15) & (a_place > 0.15)
    better = torch.minimum(a_pick, a_place) > torch.minimum(p_pick, p_place)
    return torch.where(tight & alt_safe & better, other, yaw)


def base_camera_exclusions(angles, handle_yaw, current_yaw, wrist, limits, skipped):
    """For near-base cup slots, exclude rim angles that force the wrist camera (-Y) into the base."""
    import math
    import torch

    turn = math.pi / 2 - handle_yaw[:, None]
    turn_w = torch.atan2(turn.sin(), turn.cos())

    def ok(goal):
        delta = goal - current_yaw[:, None]
        pick = wrist[:, None] - torch.atan2(delta.sin(), delta.cos())
        place = pick - turn_w
        safe = (torch.minimum(pick, place) > limits[:, 0:1] + 0.15)
        safe &= (torch.maximum(pick, place) < limits[:, 1:2] - 0.15)
        return safe & ((goal + turn).sin() > -0.75)

    keep = ok(angles[None, :]) | ok(angles[None, :] + math.pi)
    filtered = skipped | ~keep
    usable = ~filtered & ((handle_yaw[:, None] - angles[None, :]).sin() <= 0.65)
    return filtered.where(usable.any(dim=1, keepdim=True), skipped)


def base_release_margin(angles, handle, skipped):
    """Prefer a rim grip with 13-21 mm outward reach after handle alignment."""
    outward = (handle[:, None] - angles[None, :]).sin()
    preferred = skipped | (outward < .40) | (outward > .65)
    # In the near-left slot, an outward +X grip also clears the base.
    # Avoid occupying the neighbouring source cup's space with the outer finger.
    release_x = -(handle[:, None] - angles[None, :]).cos()
    diagonal = skipped | (release_x < .90) | (outward < 0) | (outward > .30)
    fallback = preferred.where(~preferred.all(dim=1, keepdim=True), skipped)
    return diagonal.where(~diagonal.all(dim=1, keepdim=True), fallback)


def camera_away_yaw(yaw, current_yaw, wrist, turn, limits):
    """At near-base cup slots, prefer the parallel pinch whose wrist camera faces +Y away from the base."""
    import math
    import torch

    into_base = (yaw + turn).sin() < 0.15
    other = yaw + math.pi
    delta = other - current_yaw
    pick = wrist - torch.atan2(delta.sin(), delta.cos())
    place = pick - torch.atan2(turn.sin(), turn.cos())
    safe = (torch.minimum(pick, place) > limits[..., 0] + 0.15)
    safe &= (torch.maximum(pick, place) < limits[..., 1] - 0.15)
    return torch.where(into_base & safe, other, yaw)


def short_arc_yaw(yaw, current, wrist, turn, limits, travel):
    """Use the shorter parallel orientation on long transfers if wrist travel permits."""
    import math
    import torch

    delta = yaw - current
    rotation = torch.atan2(delta.sin(), delta.cos())
    alternate = rotation - rotation.sign() * math.pi
    pick = wrist - alternate
    place = pick - torch.atan2(turn.sin(), turn.cos())
    safe = (torch.minimum(pick, place) > limits[..., 0] + .15)
    safe &= (torch.maximum(pick, place) < limits[..., 1] - .15)
    use = (travel > .70) & (rotation.abs() > math.pi / 2) & safe
    return torch.where(use, current + alternate, yaw)


def crosses_cups(origin, destination, cups, finished):
    # A swept disc includes the bowl rim, cup handle, outer finger and lateral tracking error.
    path = destination - origin
    delta = cups - origin[:, None]
    fraction = (delta * path[:, None]).sum(-1) / path.square().sum(-1, keepdim=True).clamp_min(1e-8)
    offset = delta - fraction.clamp(0, 1)[..., None] * path[:, None]
    return (finished & (offset.norm(dim=-1) < .16)).any(dim=1)


def crossing_ready(ready, bowl, origin, destination, cups, finished, vz):
    crossing = crosses_cups(origin, destination, cups, finished)
    return ready & (~bowl | ~crossing | (vz >= -.03))


def load_expert():
    """Load the existing motion kernel in a private namespace after Isaac launch."""
    from simulator.datagen.state_machine import tableware_sorting_multi as original

    spec = spec_from_file_location("_color16_motion", original.__file__)
    motion = module_from_spec(spec)
    spec.loader.exec_module(motion)
    return build_expert(motion)


def build_expert(motion):
    if motion.__name__ != "_color16_motion":
        raise ValueError("requires isolated motion module")
    motion._NAMES = ASSETS
    motion.MAX_OBJECTS = len(ASSETS)
    motion.category_of = lambda name: KINDS[name.split("_")[0]] + "s"
    motion._BASKETS = ("green_basket", "red_basket")
    motion.BASKET_POSITIONS = {k + "_basket": v[:2] for k, v in BINS.items()}

    class Expert(motion.TablewareSortingMultiStateMachine):
        center_bases = False
        MAX_STEPS = len(ASSETS) * sum(motion._PHASE_TIMEOUTS)
        order_fn = staticmethod(lambda layout: layout.order)

        def setup(self, env):
            if not hasattr(env, "color_layouts") or self.official_eval is not None:
                raise ValueError("Color16 diagnostics only")
            super().setup(env)
            self._basket_half_xy = (
                self._damping.new_tensor(
                    [BINS[color][2:] for color in ("green", "red")]
                )
                / 2
            )

        def reset(self, mode="dp"):
            cfg = getattr(self.env, "cfg", None)
            self.plans, table = batch_targets(
                self.env.color_layouts,
                mode,
                outer_white_first=getattr(cfg, "outer_white_first", False),
                space_white_pair=getattr(cfg, "space_white_pair", False),
                white_rightward=getattr(cfg, "white_rightward", False),
                full_row_outward=getattr(cfg, "full_row_outward", False),
                orange_row_outward=getattr(cfg, "orange_row_outward", False),
                travel_weight=getattr(cfg, "travel_weight", 0.0),
            )
            # Only the private adapter sees the compatibility fields used in parent reset.
            env = self.env
            self.env = SimpleNamespace(
                scene=env.scene,
                device=env.device,
                multi_layouts=[
                    SimpleNamespace(poses=scene.poses(), order=order)
                    for scene, order in zip(
                        env.color_layouts, table["targets"], strict=True
                    )
                ],
            )
            try:
                super().reset()
            finally:
                self.env = env
            self.slots = self._damping.new_tensor(table["slots"])
            self.support = self._row.new_tensor(table["support"])
            if self.center_bases:
                # The first two floor releases landed 6–10 mm toward the robot.
                # Shift only the commanded base approach, never the acceptance reference.
                for lane, plan in enumerate(self.plans):
                    for index, t in enumerate(plan):
                        if t.place.text == "Place the bowl." and t.support == -1:
                            self.slots[lane, index, 1] += 0.004
            self.retried = self.env_done.clone()
            self.finished_cups = self.visible & False
            self.saved_pos = self._start.clone()
            self.drift = self._start.new_zeros(len(self._row))

        align_bases = False
        cup_reach = False
        cup_brake = False
        diagonal_pick = False
        rim_pick = False
        floor_guard = False
        avoid_neighbor = False
        wrist_guard = False
        short_arc = False

        def _select_grasp(self, obj_id, centres, item_yaws):
            if not (self.diagonal_pick or self.rim_pick or self.avoid_neighbor or self.wrist_guard or self.short_arc):
                return super()._select_grasp(obj_id, centres, item_yaws)
            # At either outer table edge (|x - 7.0| > 0.35), 15/30 deg cup approaches stall before closure.
            x = centres[self._row, obj_id, 0] - self.env.scene.env_origins[:, 0]
            previous = self._skip_grasp
            self._skip_grasp = previous.clone()
            if self.diagonal_pick:
                outer = (x > 7.35) | (x < 6.65)
                if centres.shape[-1] >= 2:
                    y = centres[self._row, obj_id, 1] - self.env.scene.env_origins[:, 1]
                    outer = outer | (((x - 7.0).abs() > 0.28) & (((x - 7.0).square() + (y - 2.4).square()).sqrt() > 0.625))
                self._skip_grasp[:, 1:3] |= (self._cup[obj_id] & outer)[:, None]
            near_base_slot = False
            if self.rim_pick:
                if len(self.plans) != 1:
                    raise ValueError("rim pick requires a single diagnostic lane")
                slot_name = self.plans[0][int(self.index[0])].place.slot
                if slot_name in ("slot/white/0", "slot/white/1"):
                    handle = motion.CUP_HANDLE_YAW + item_yaws[self._row, obj_id]
                    self._skip_grasp = rim_exclusions(self._grasp_angles, handle, self._skip_grasp)
                    if slot_name == "slot/white/0":
                        near_base_slot = True
                        if self.wrist_guard and bool(self._cup[obj_id].all()):
                            self._skip_grasp = base_camera_exclusions(
                                self._grasp_angles, handle, self._current_hand_yaw,
                                self._current_wrist, self._limits[:, 6], self._skip_grasp,
                            )
                            self._skip_grasp = base_release_margin(
                                self._grasp_angles, handle, self._skip_grasp
                            )
            try:
                if self.avoid_neighbor:
                    if len(self.plans) != 1:
                        raise ValueError("neighbor check requires a single diagnostic lane")
                    self._skip_grasp = avoid_neighbor(
                        self.plans[0], int(self.index[0]), self._grasp_angles,
                        motion.CUP_HANDLE_YAW + item_yaws[self._row, obj_id], self._skip_grasp,
                        floor_guard=self.floor_guard,
                    )
                result = super()._select_grasp(obj_id, centres, item_yaws)
                if self.short_arc and bool(self._cup[obj_id].all()):
                    import math
                    yaw, offset, choice = result
                    travel = (centres[self._row, obj_id] - self._last_hand[:, :2]).norm(dim=1)
                    turn = math.pi / 2 - motion.CUP_HANDLE_YAW - item_yaws[self._row, obj_id]
                    yaw = short_arc_yaw(yaw, self._current_hand_yaw, self._current_wrist,
                                        turn, self._limits[:, 6], travel)
                    result = yaw, offset, choice
                if self.wrist_guard and bool(self._cup[obj_id].all()):
                    import math
                    yaw, offset, choice = result
                    turn = math.pi / 2 - motion.CUP_HANDLE_YAW - item_yaws[self._row, obj_id]
                    yaw = wrist_yaw(yaw, self._current_hand_yaw, self._current_wrist,
                                    turn, self._limits[:, 6])
                    if near_base_slot:
                        yaw = camera_away_yaw(yaw, self._current_hand_yaw, self._current_wrist,
                                              turn, self._limits[:, 6])
                    return yaw, offset, choice
                return result
            finally:
                self._skip_grasp = previous
        crossing_guard = False
        high_carry = False
        approach_guard = False
        bowl_guard = False
        high_retreat = False
        fourth_only = False

        def get_action(self, env):
            phase = int(self.phase[0])
            guard = (self.approach_guard or self.bowl_guard) and phase == 0
            if guard:
                before = getattr(self, "_hover_xyz", self._last_hand)
            if self.high_retreat or self.fourth_only or self.high_carry or self.bowl_guard:
                from color16.retreat_height import retreat_height

                if len(self.plans) != 1:
                    raise ValueError("high retreat requires a single diagnostic lane")
                base = motion._TRANSFER_HEIGHT
                base_hover = getattr(motion, "_HOVER_HEIGHT", None)
                level = self.plans[0][int(self.index[0])].place.level if phase == 7 else 0
                # Only the privately loaded kernel sees the temporary hover/retreat target.
                try:
                    if phase == 0 and self.bowl_guard and base_hover is not None:
                        idx = self.order[self._row, self.index]
                        obj_bottom = float((self._positions()[0, idx[0], 2] + self._bottoms[idx[0]] - env.scene.env_origins[0, 2]).item())
                        is_cup = bool(self._cup[idx[0]].item())
                        # Keep fingertips >= 6 cm above target rim (accounting for IK arc dip)
                        # so tall 2-4 bowl stacks and cups are never bumped before aiming.
                        needed_hover = obj_bottom + (0.265 if is_cup else 0.235)
                        motion._HOVER_HEIGHT = max(base_hover, min(needed_hover, 1.055))
                    if self.high_retreat or self.fourth_only:
                        motion._TRANSFER_HEIGHT = retreat_height(base, phase, level, fourth_only=self.fourth_only)
                    if self.high_carry and phase == 4:
                        if int(self.phase_steps[0]) == 0:
                            idx = self.order[self._row, self.index]
                            pos = self._positions()[self._row, idx, :2]
                            dest = self.slots[self._row, self.index] + env.scene.env_origins[:, :2]
                            self._over_cups = bool((self._bowl[idx] & crosses_cups(
                                pos, dest, self.saved_pos[..., :2], self.finished_cups))[0])
                        # Keep the crossing height until aligned, even after clearing the last cup.
                        if self._over_cups:
                            motion._TRANSFER_HEIGHT = base + .068
                    action = super().get_action(env)
                finally:
                    motion._TRANSFER_HEIGHT = base
                    if base_hover is not None:
                        motion._HOVER_HEIGHT = base_hover
            else:
                action = super().get_action(env)
            if guard:
                idx = self.order[self._row, self.index]
                speed = (self._last_hand[:, :2] - before[:, :2]).norm(dim=1) / env.step_dt
                vz = (self._last_hand[:, 2] - before[:, 2]) / env.step_dt
                self._hover_xyz = self._last_hand.clone()
                xy_error = (self.debug_pose_target[:, :2] - self._last_hand[:, :2]).norm(dim=1)
                if self.approach_guard and self.bowl_guard:
                    self._advance_phase = aim_descent_ready(
                        self._advance_phase, xy_error, speed, self.phase_steps, self._timeout[0], vz=vz
                    )
                else:
                    guarded = self._cup[idx] & self.approach_guard
                    if self.bowl_guard:
                        source_z = self._start[self._row, idx, 2] - env.scene.env_origins[:, 2]
                        guarded = guarded | table_bowl(self._bowl[idx], source_z)
                    self._advance_phase = cup_descent_ready(
                        self._advance_phase, guarded, speed, self.phase_steps, self._timeout[0]
                    )
            if self.crossing_guard and phase == 3:
                idx = self.order[self._row, self.index]
                held = self._positions()[self._row, idx]
                vz = (held[:, 2] - getattr(self, "_lift_z", held[:, 2])) / env.step_dt
                self._lift_z = held[:, 2].clone()
                dest = self.slots[self._row, self.index] + env.scene.env_origins[:, :2]
                ready = crossing_ready(self._advance_phase, self._bowl[idx], held[:, :2],
                                       dest, self.saved_pos[..., :2], self.finished_cups, vz)
                # A stalled lift must still terminate at the existing phase timeout.
                self._abort |= self._advance_phase & ~ready & (self.phase_steps >= self._timeout[3])
                self._advance_phase = ready
            # Both placement solvers are masked outside phase 5. Single-lane
            # collection can skip their Jacobians and solves entirely there.
            single = len(self.plans) == 1
            place = None
            if single and phase == 5 and (self.align_bases or self.cup_reach):
                place = self.plans[0][int(self.index[0])].place.text
            if self.align_bases and (not single or place == "Place the bowl."):
                from color16.base_alignment import correct

                action = correct(self, env, action)
            if self.cup_reach and (not single or place == "Place the cup."):
                from color16.cup_reach import reach

                action = reach(self, env, action)
            if self.cup_brake:
                from color16.cup_brake import brake

                action = brake(self, env, action)
            return action

        def advance(self):
            self.retried |= self._retry
            pos = self._positions()
            movement = (
                (pos - self.saved_pos).norm(dim=-1).masked_fill(~self.finished_cups, 0)
            )
            self.drift = self.drift.maximum(movement.amax(dim=1))
            idx = self.order[self._row, self.index]
            done = self._advance_phase & (self.phase == 7) & self._cup[idx]
            self.finished_cups[self._row, idx] |= done
            self.saved_pos[self._row, idx] = pos[self._row, idx].where(
                done[:, None], self.saved_pos[self._row, idx]
            )
            super().advance()

        def fine_text(self, env_id, index, stage):
            if stage not in (0, 1, 2, 3):
                raise ValueError("unknown stage")
            return self.plans[env_id][index].cue(motion._STAGE.index(stage)).text

        def success_mask(self, env):
            raise RuntimeError("Color16 diagnostic has no official score")

    return Expert
