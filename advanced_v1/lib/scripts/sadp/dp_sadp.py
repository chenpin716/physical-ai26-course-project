"""DP+SADP: one module that plans Pick/Place actions (DP) and switches between them (SADP).

- ``DPActionPlanner`` (DP): orders the target objects with the bitmask DP and expands each object into the
  action plan ``Pick -> Place``. It also re-plans after a failure: a retried object keeps its slot, and an
  object that keeps failing is deferred to the end of the plan once.
- ``SADPSwitcher`` (SADP): watches each env and decides when the current action is done or failed. Switch
  points sit on physically checkable states, from proprioception only (finger width and hand position):
    * Pick done: the fingers hold something (not open, not empty) and the hand has risen ``lift_m`` above
      its lowest point in this Pick, for ``hold_frames`` frames.
    * Place done: the fingers open over the target basket and stay open for ``release_frames`` frames.
    * Failures: an empty pinch reopens and retries Pick; a release outside the basket is a drop and goes
      back to Pick; timeouts skip the object.
- ``DPSADP`` joins them behind the switcher interface ``scripts/rollout.py`` expects.

``scene="v2"`` (tableware_sorting_multi) plans same-category instances with
``dp_planner_multi.MultiInstanceDPPlanner`` from ``env.multi_layouts``, names only the category
(``Pick the cup.``), and checks releases against the V2 basket geometry.

``instruction_mode="object"`` sends the object-level instruction during both actions, so an object-level
checkpoint can run under Pick/Place monitoring; ``"action"`` sends ``Pick the ...`` / ``Place the ... into
the ...`` for a checkpoint fine-tuned on the Pick/Place relabel (scripts/datagen/relabel_pick_place_subtasks.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from scripts.sadp.subtask_done_head import COARSE_TO_OBJECTS, OBJ_NAME_TO_INSTR, objects_to_atomic_instructions

OBJ_LABEL = {
    "bowl_1": "black bowl", "bowl_2": "gray bowl", "orange_cup": "orange cup",
    "white_cup": "white cup", "knife": "knife", "fork": "fork",
}
OBJ_BASKET = {
    "bowl_1": "green_basket", "bowl_2": "green_basket", "orange_cup": "red_basket",
    "white_cup": "red_basket", "knife": "white_basket", "fork": "white_basket",
}
# Env-local basket centres and half sizes (tableware_sorting_env_cfg.BASKET_POSITIONS / BASKET_SIZE).
BASKET_XY = {"green_basket": (6.74, 2.72), "white_basket": (7.0, 2.72), "red_basket": (7.26, 2.72)}
BASKET_HALF_XY = (0.112, 0.0775)
# V2 (tableware_sorting_multi.layout): instance pools, 260 x 225 baskets.
V2_WORD = {"bowl": "bowl", "cup": "cup", "knife": "utensil", "fork": "utensil"}
V2_BASKET = {"bowl": "green_basket", "cup": "red_basket", "utensil": "white_basket"}
V2_BASKET_XY = {"green_basket": (6.72, 2.72), "white_basket": (7.0, 2.72), "red_basket": (7.28, 2.72)}
V2_BASKET_HALF_XY = (0.130, 0.1125)


def v2_word(obj: str) -> str:
    return V2_WORD[obj.split("_")[0]]


def pick_instruction(obj: str) -> str:
    return f"Pick the {OBJ_LABEL[obj]}."


def place_instruction(obj: str) -> str:
    return f"Place the {OBJ_LABEL[obj]} into the {OBJ_BASKET[obj].replace('_', ' ')}."


PICK_PLACE_SUBTASKS: tuple[str, ...] = tuple(
    text for obj in OBJ_LABEL for text in (pick_instruction(obj), place_instruction(obj))
)
PICK_PLACE_TO_ID = {text: i for i, text in enumerate(PICK_PLACE_SUBTASKS)}
_INSTR_TO_OBJ = {instr: obj for obj, instr in OBJ_NAME_TO_INSTR.items()}

Unit = tuple[str, str]  # (object, "pick" | "place")


class DPActionPlanner:
    """DP: target objects -> ordered Pick/Place action plan, and re-planning after failures."""

    def __init__(
        self,
        *,
        use_dp: bool = True,
        instruction_mode: str = "action",
        stackable_objs: tuple[str, ...] = ("bowl_2",),
        scene: str = "v1",
    ) -> None:
        if instruction_mode not in ("action", "object"):
            raise ValueError(f"instruction_mode must be 'action' or 'object', got {instruction_mode!r}")
        if scene not in ("v1", "v2"):
            raise ValueError(f"scene must be 'v1' or 'v2', got {scene!r}")
        if scene == "v2" and instruction_mode != "action":
            raise ValueError("V2 has no object-level instructions; use instruction_mode='action'.")
        self.scene = scene
        self.use_dp = use_dp
        self.instruction_mode = instruction_mode
        self.stackable_objs = stackable_objs
        self.dp = None
        if use_dp:
            from scripts.sadp.dp_planner import BitmaskDPPlanner
            self.dp = BitmaskDPPlanner()

    def basket_of(self, obj: str) -> tuple[tuple[float, float], tuple[float, float]]:
        """(centre, half size) of the object's basket, env-local."""
        if self.scene == "v2":
            return V2_BASKET_XY[V2_BASKET[v2_word(obj)]], V2_BASKET_HALF_XY
        return BASKET_XY[OBJ_BASKET[obj]], BASKET_HALF_XY

    def _v2_order(self, env, e: int) -> list[str]:
        from scripts.sadp.dp_planner_multi import Instance, MultiInstanceDPPlanner

        layout = env.multi_layouts[e]
        below = {upper: lower for stack in layout.stacks for lower, upper in zip(stack, stack[1:])}
        cats = {"bowl": "bowls", "cup": "cups", "knife": "cutlery", "fork": "cutlery"}
        objs = [Instance(n, cats[n.split("_")[0]], p[0], p[1], below=below.get(n)) for n, p in layout.poses.items()]
        if not self.use_dp:  # fixed rule: table-stack top first, then nearest to the robot
            level = {n: k for stack in layout.stacks for k, n in enumerate(stack)}
            return sorted(layout.poses, key=lambda n: (-level.get(n, 0), (layout.poses[n][0] - 7.0) ** 2 + (layout.poses[n][1] - 2.4) ** 2))
        return [objs[i].name for i in MultiInstanceDPPlanner().order(objs)]

    def object_order(self, coarse: str, env=None, e: int = 0) -> list[str]:
        if self.scene == "v2":
            return self._v2_order(env, e)
        if env is not None and getattr(env, "tableware_plans", None) is not None and env.tableware_plans[e] is not None:
            objs = list(env.tableware_plans[e].targets)
            if self.dp is not None and len(objs) > 1:
                return [_INSTR_TO_OBJ[i] for i in self.dp.plan_from_env(env, e, tuple(objs), use_stack=False)]
            return objs
        return list(COARSE_TO_OBJECTS.get(coarse, ("bowl_1",)))

    def plan(self, coarse: str, env=None, e: int = 0) -> list[Unit]:
        return [(o, kind) for o in self.object_order(coarse, env, e) for kind in ("pick", "place")]

    def texts(self, units: list[Unit]) -> list[str]:
        if self.scene == "v2":
            return [f"Pick the {v2_word(o)}." if kind == "pick" else
                    f"Place the {v2_word(o)} into the {V2_BASKET[v2_word(o)].replace('_', ' ')}." for o, kind in units]
        if self.instruction_mode == "action":
            return [pick_instruction(o) if kind == "pick" else place_instruction(o) for o, kind in units]
        # Object mode: both actions keep the object-level (Put/Stack) instruction of that object.
        order = list(dict.fromkeys(o for o, _ in units))
        object_text = dict(zip(order, objects_to_atomic_instructions(order, stackable_objs=self.stackable_objs)))
        return [object_text[o] for o, _ in units]

    @staticmethod
    def defer(units: list[Unit], pick_index: int) -> list[Unit]:
        """Move the object whose Pick sits at ``pick_index`` (with its Place) to the end of the plan."""
        return units[:pick_index] + units[pick_index + 2:] + units[pick_index:pick_index + 2]


@dataclass
class _EnvState:
    units: list[Unit]
    texts: list[str]
    ptr: int = 0
    steps: int = 0
    min_z: float = float("inf")
    lift_streak: int = 0
    held: bool = False
    open_streak: int = 0
    empty_streak: int = 0
    attempts: int = 0
    pick_timeouts: int = 0
    deferred: tuple[str, ...] = ()
    version: int = 0


class SADPSwitcher:
    """SADP: per-env done/failure rules for the current Pick/Place action; asks the planner to re-plan."""

    def __init__(
        self,
        planner: DPActionPlanner,
        *,
        open_threshold: float = 0.020,  # dp300: open 0.027-0.029, held 0.0018-0.008 (mean finger joint)
        empty_grip_threshold: float = 0.0010,
        empty_grip_stall_steps: int = 30,
        lift_m: float = 0.04,
        hold_frames: int = 5,
        release_frames: int = 6,
        basket_margin: float = 0.04,
        min_steps: int = 15,
        max_pick_steps: int = 450,
        max_place_steps: int = 450,
        max_attempts: int = 2,
        reopen_steps: int = 10,
        last_pick_retries: int | None = None,
    ) -> None:
        self.planner = planner
        self.open_threshold = open_threshold
        self.empty_grip_threshold = empty_grip_threshold
        self.empty_grip_stall_steps = empty_grip_stall_steps
        self.lift_m = lift_m
        self.hold_frames = hold_frames
        self.release_frames = release_frames
        self.basket_margin = basket_margin
        self.min_steps = min_steps
        self.max_pick_steps = max_pick_steps
        self.max_place_steps = max_place_steps
        self.max_attempts = max_attempts
        self.reopen_steps = reopen_steps
        # None = original rule (a Pick timeout skips the object, even the last one, whose Place text then stays
        # active with nothing held). N = the last remaining object instead gets N fresh Pick windows (policy
        # reset), then keeps its Pick active and monitored until a real lift or the episode ends.
        self.last_pick_retries = last_pick_retries
        self.envs: list[_EnvState] = []
        self.reopen_left: list[int] = []

    def start(self, plans: list[list[Unit]]) -> None:
        self.envs = [_EnvState(units=units, texts=self.planner.texts(units)) for units in plans]
        self.reopen_left = [0] * len(self.envs)

    def _restart(self, s: _EnvState) -> None:
        s.version += 1
        s.steps, s.min_z, s.lift_streak, s.open_streak, s.empty_streak, s.held = 0, float("inf"), 0, 0, 0, False

    def _advance(self, s: _EnvState) -> None:
        s.ptr += 1
        self._restart(s)
        # Pick only completes while holding, so a Place starts held (an immediate open is a drop).
        s.held = s.ptr < len(s.units) and s.units[s.ptr][1] == "place"
        if not s.held:
            s.attempts = 0
            s.pick_timeouts = 0

    def _back_to_pick(self, s: _EnvState) -> None:
        """Retry the current object's Pick; after ``max_attempts`` the planner defers it once."""
        obj = s.units[s.ptr][0]
        if s.units[s.ptr][1] == "place":
            s.ptr -= 1
        s.attempts += 1
        if s.attempts >= self.max_attempts and obj not in s.deferred and s.ptr + 2 < len(s.units):
            s.units = self.planner.defer(s.units, s.ptr)
            s.texts = self.planner.texts(s.units)
            s.deferred += (obj,)
            s.attempts = 0
        self._restart(s)

    def _skip_object(self, s: _EnvState) -> None:
        if s.units[s.ptr][1] == "pick":
            s.ptr += 1
        self._advance(s)

    def update(self, grips: list[float], hands: list[list[float]], done_mask: torch.Tensor) -> list[int]:
        """One frame of rules for every env; returns the envs whose action changed (policy reset)."""
        reset_envs: list[int] = []
        for e, (s, grip, hand) in enumerate(zip(self.envs, grips, hands)):
            if bool(done_mask[e]) or s.ptr >= len(s.units):
                continue
            if self.reopen_left[e] > 0:
                self.reopen_left[e] -= 1
                if self.reopen_left[e] == 0:
                    reset_envs.append(e)
                continue
            obj, kind = s.units[s.ptr]
            s.steps += 1
            is_open = grip > self.open_threshold
            is_empty = grip < self.empty_grip_threshold
            s.empty_streak = s.empty_streak + 1 if is_empty else 0
            last = s.ptr + 1 >= len(s.units)
            before = s.version

            if s.empty_streak >= self.empty_grip_stall_steps:
                # Closed on nothing (missed pinch, or the object slipped out): reopen, then Pick again.
                self.reopen_left[e] = self.reopen_steps
                self._back_to_pick(s)
                continue

            if kind == "pick":
                s.min_z = min(s.min_z, hand[2])
                holding = not is_open and not is_empty
                lifted = holding and hand[2] - s.min_z >= self.lift_m
                s.lift_streak = s.lift_streak + 1 if lifted else 0
                if s.steps >= self.min_steps and s.lift_streak >= self.hold_frames:
                    self._advance(s)
                elif s.steps >= self.max_pick_steps:
                    if self.last_pick_retries is None or s.ptr + 2 < len(s.units):
                        self._skip_object(s)
                    elif s.pick_timeouts < self.last_pick_retries:
                        s.pick_timeouts += 1
                        self._restart(s)
            else:
                s.held |= not is_open and not is_empty
                if s.held and is_open:
                    s.open_streak += 1
                    (cx, cy), (hx, hy) = self.planner.basket_of(obj)
                    inside = (abs(hand[0] - cx) <= hx + self.basket_margin
                              and abs(hand[1] - cy) <= hy + self.basket_margin)
                    if s.open_streak >= self.release_frames:
                        if not inside:
                            self._back_to_pick(s)
                        elif last:
                            s.ptr = len(s.units)  # Episode finished: keep the last instruction active.
                        else:
                            self._advance(s)
                else:
                    s.open_streak = 0
                if s.ptr < len(s.units) and s.version == before and s.steps >= self.max_place_steps:
                    self._skip_object(s)
            if s.version != before and s.ptr < len(s.units):
                reset_envs.append(e)
        return reset_envs


class DPSADP:
    """DP plans the Pick/Place actions, SADP switches between them; the switcher interface rollout.py uses."""

    def __init__(
        self,
        *,
        instruction_mode: str = "action",
        use_dp_planner: bool = True,
        stackable_objs: tuple[str, ...] = ("bowl_2",),
        scene: str = "v1",
        **switch_rules,
    ) -> None:
        self.planner = DPActionPlanner(
            use_dp=use_dp_planner, instruction_mode=instruction_mode, stackable_objs=stackable_objs, scene=scene,
        )
        self.switcher = SADPSwitcher(self.planner, **switch_rules)
        self.reopen_lift: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    # Views used by rollout.py (same names as the baseline switcher).
    @property
    def envs(self) -> list[_EnvState]:
        return self.switcher.envs

    @property
    def queues(self) -> list[list[str]]:
        return [s.texts for s in self.switcher.envs]

    @property
    def ptr(self) -> list[int]:
        return [s.ptr for s in self.switcher.envs]

    @property
    def reopen_left(self) -> list[int]:
        return self.switcher.reopen_left

    @property
    def reopen_steps(self) -> int:
        return self.switcher.reopen_steps

    def reset(self, coarse_instructions: list[str], env=None) -> list[str]:
        self.switcher.start([self.planner.plan(c, env, e) for e, c in enumerate(coarse_instructions)])
        self.reopen_lift = {}
        return self.active_instructions()

    def active_instructions(self) -> list[str]:
        return [s.texts[min(s.ptr, len(s.texts) - 1)] for s in self.switcher.envs]

    def override_recovery_actions(self, actions: torch.Tensor, joint_pos: torch.Tensor) -> torch.Tensor:
        """Hold (or lift, if set) the arm and open the gripper during reopen windows, as the baseline does."""
        if not any(self.reopen_left):
            return actions
        out = actions.clone()
        for e, left in enumerate(self.reopen_left):
            if left > 0:
                lift = self.reopen_lift.get(e)
                if lift is None:
                    out[e, :7] = joint_pos[e, :7]
                else:
                    start, dq = lift
                    u = (self.reopen_steps - left + 1) / self.reopen_steps
                    out[e, :7] = start + dq * (u * u * (3 - 2 * u))
                out[e, 7] = 1.0
        return out

    def set_reopen_lift(self, e: int, start: torch.Tensor, dq: torch.Tensor) -> None:
        self.reopen_lift[e] = (start, dq)

    def clear_reopen_lift(self, e: int) -> None:
        self.reopen_lift.pop(e, None)

    @torch.inference_mode()
    def step(
        self,
        front_rgb: torch.Tensor | None,
        wrist_rgb: torch.Tensor | None,
        state: torch.Tensor,
        done_mask: torch.Tensor,
        ee_pos: torch.Tensor | None = None,
    ) -> tuple[list[str], list[int]]:
        """``state``: (N, 9) joint positions with the two finger joints last; ``ee_pos``: (N, 3) env-local hand."""
        if ee_pos is None:
            raise ValueError("DPSADP needs the env-local hand position (ee_pos)")
        reset_envs = self.switcher.update(state[:, 7:9].mean(dim=-1).tolist(), ee_pos.tolist(), done_mask)
        return self.active_instructions(), reset_envs
