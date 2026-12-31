"""Lightweight SADP (Subgoal-Aware Diffusion Policy) subtask completion head and online switcher."""

from __future__ import annotations

from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F

OBJECT_SUBTASKS: tuple[tuple[str, str], ...] = (
    ("bowl_1", "Put the black bowl into the green basket."),
    ("bowl_2", "Put the gray bowl into the green basket."),
    ("orange_cup", "Put the orange cup into the red basket."),
    ("white_cup", "Put the white cup into the red basket."),
    ("knife", "Put the knife into the white basket."),
    ("fork", "Put the fork into the white basket."),
    ("stack_bowl_1", "Stack the black bowl into the green basket."),
    ("stack_bowl_2", "Stack the gray bowl into the green basket."),
)

OBJ_NAME_TO_INSTR: dict[str, str] = {k: v for k, v in OBJECT_SUBTASKS[:6]}
OBJ_NAME_TO_STACK_INSTR: dict[str, str] = {
    "bowl_1": "Stack the black bowl into the green basket.",
    "bowl_2": "Stack the gray bowl into the green basket.",
}
INSTR_TO_ID: dict[str, int] = {instr: idx for idx, (_, instr) in enumerate(OBJECT_SUBTASKS)}
ID_TO_INSTR: dict[int, str] = {idx: instr for idx, (_, instr) in enumerate(OBJECT_SUBTASKS)}


def objects_to_atomic_instructions(
    objs: tuple[str, ...] | list[str],
    *,
    use_stack: bool = True,
    stackable_objs: tuple[str, ...] = ("bowl_2",),
) -> list[str]:
    """Convert an ordered object list to canonical atomic instructions.

    Only uses `Stack` on 2nd+ bowls whose `Stack` class is in `stackable_objs`
    (prevents emitting zero-shot OOD `Stack the black bowl` prompts when the
    dataset only has `Stack the gray bowl` demonstrations).
    """
    out: list[str] = []
    bowls_seen = 0
    for o in objs:
        is_bowl = o in OBJ_NAME_TO_STACK_INSTR
        if use_stack and is_bowl and bowls_seen >= 1 and o in stackable_objs:
            out.append(OBJ_NAME_TO_STACK_INSTR[o])
        else:
            out.append(OBJ_NAME_TO_INSTR[o])
        if is_bowl:
            bowls_seen += 1
    return out

# Canonical coarse-instruction -> ordered object-level atomic subtask queue
COARSE_TO_OBJECTS: dict[str, tuple[str, ...]] = {
    "Put the bowl into the green basket.": ("bowl_1",),
    "Put the black bowl into the green basket.": ("bowl_1",),
    "Put the gray bowl into the green basket.": ("bowl_2",),
    "Put the orange cup into the red basket.": ("orange_cup",),
    "Put the white cup into the red basket.": ("white_cup",),
    "Put the knife into the white basket.": ("knife",),
    "Put the fork into the white basket.": ("fork",),
    "Put all the bowls into the green basket.": ("bowl_1", "bowl_2"),
    "Put all the cups into the red basket.": ("orange_cup", "white_cup"),
    "Put all the cutlery into the white basket.": ("knife", "fork"),
    "Sort all tableware into their matching baskets.": (
        "bowl_1", "bowl_2", "orange_cup", "white_cup", "knife", "fork",
    ),
}


class _ConvEncoder(nn.Module):
    """Fast 4-stage CNN encoder for 128x128 RGB frames (no external pretrained weights required)."""

    def __init__(self, out_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, out_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SubtaskDoneHead(nn.Module):
    """Multi-head SADP monitor: shared backbone predicting both subtask_done (1) and stage (4)."""

    def __init__(
        self,
        state_dim: int = 9,
        num_subtasks: int = len(OBJECT_SUBTASKS),
        num_stages: int = 4,
        img_size: int = 128,
        state_mean: list[float] | None = None,
        state_std: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.state_dim = state_dim
        self.num_subtasks = num_subtasks
        self.num_stages = num_stages
        self.front_enc = _ConvEncoder(128)
        self.wrist_enc = _ConvEncoder(128)
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 64),
            nn.SiLU(inplace=True),
        )
        self.subtask_emb = nn.Embedding(num_subtasks, 32)
        self.trunk = nn.Sequential(
            nn.Linear(128 + 128 + 64 + 32, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
        )
        self.done_head = nn.Linear(128, 1)
        self.stage_head = nn.Linear(128, num_stages)
        mean = torch.zeros(state_dim) if state_mean is None else torch.tensor(state_mean, dtype=torch.float32)
        std = torch.ones(state_dim) if state_std is None else torch.tensor(state_std, dtype=torch.float32).clamp_min(1e-4)
        self.register_buffer("state_mean", mean)
        self.register_buffer("state_std", std)

    def _prep_img(self, img: torch.Tensor) -> torch.Tensor:
        # Accepts (B, H, W, 3) uint8/float or (B, 3, H, W) float
        if img.ndim == 4 and img.shape[-1] in (3, 4):
            img = img[..., :3].permute(0, 3, 1, 2)
        img = img.float()
        if img.max() > 1.5:
            img = img / 255.0
        if img.shape[-2:] != (self.img_size, self.img_size):
            img = F.interpolate(img, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        return img

    def forward(
        self,
        front_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        state: torch.Tensor,
        subtask_id: torch.Tensor,
        return_stage: bool = False,
    ):
        f_feat = self.front_enc(self._prep_img(front_rgb))
        w_feat = self.wrist_enc(self._prep_img(wrist_rgb))
        s_norm = (state.float() - self.state_mean) / self.state_std
        s_feat = self.state_mlp(s_norm)
        t_feat = self.subtask_emb(subtask_id.long())
        h = self.trunk(torch.cat([f_feat, w_feat, s_feat, t_feat], dim=-1))
        done_logit = self.done_head(h).squeeze(-1)
        if return_stage:
            return done_logit, self.stage_head(h)
        return done_logit


class SADPSubtaskSwitcher:
    """Vectorized online subtask switcher with sliding-window hysteresis & empty-grasp recovery."""

    def __init__(
        self,
        done_head: SubtaskDoneHead,
        device: str | torch.device = "cuda",
        prob_threshold: float = 0.75,
        window_size: int = 6,
        window_hits: int = 3,
        min_subtask_steps: int = 130,
        max_subtask_steps: int = 450,
        empty_grip_threshold: float = 0.0010,
        empty_grip_stall_steps: int = 30,
        reopen_steps: int = 10,
        use_dp_planner: bool = True,
        stackable_objs: tuple[str, ...] = ("bowl_2",),
        retry_skipped: bool = False,
        max_retry_passes: int = 1,
    ) -> None:
        self.done_head = done_head.to(device).eval()
        self.device = torch.device(device)
        self.prob_threshold = prob_threshold
        self.window_size = window_size
        self.window_hits = window_hits
        self.min_subtask_steps = min_subtask_steps
        self.max_subtask_steps = max_subtask_steps
        self.empty_grip_threshold = empty_grip_threshold
        self.empty_grip_stall_steps = empty_grip_stall_steps
        self.reopen_steps = reopen_steps
        self.use_dp_planner = use_dp_planner
        self.stackable_objs = stackable_objs
        # Opt-in: subtasks left by the 450-frame timeout are appended once the queue is exhausted.
        self.retry_skipped = retry_skipped
        self.max_retry_passes = max_retry_passes
        self.dp_planner = None
        if use_dp_planner:
            from scripts.sadp.dp_planner import BitmaskDPPlanner
            self.dp_planner = BitmaskDPPlanner()
        self.queues: list[list[str]] = []
        self.ptr: list[int] = []
        self.steps_in_subtask: list[int] = []
        self.done_streak: list[int] = []
        self.done_window: list[deque[int]] = []
        self.empty_grip_streak: list[int] = []
        self.reopen_left: list[int] = []

    def reset(self, coarse_instructions: list[str], env=None) -> list[str]:
        use_stack = self.done_head.num_subtasks >= 8
        self.queues = []
        for e, coarse in enumerate(coarse_instructions):
            if env is not None and hasattr(env, "tableware_plans") and env.tableware_plans[e] is not None:
                objs = tuple(env.tableware_plans[e].targets)
                if self.dp_planner is not None and len(objs) > 1:
                    self.queues.append(
                        self.dp_planner.plan_from_env(
                            env, e, objs, use_stack=use_stack, stackable_objs=self.stackable_objs
                        )
                    )
                    continue
            else:
                objs = COARSE_TO_OBJECTS.get(coarse, ("bowl_1",))
            self.queues.append(
                objects_to_atomic_instructions(objs, use_stack=use_stack, stackable_objs=self.stackable_objs)
            )
        n = len(self.queues)
        self.ptr = [0] * n
        self.steps_in_subtask = [0] * n
        self.done_streak = [0] * n
        self.done_window = [deque(maxlen=self.window_size) for _ in range(n)]
        self.empty_grip_streak = [0] * n
        self.reopen_left = [0] * n
        self.last_stage = [0] * n
        self.stage_stall_steps = [0] * n
        self.skipped = [[] for _ in range(n)]
        self.retry_passes = [0] * n
        return self.active_instructions()

    def active_instructions(self) -> list[str]:
        return [q[min(p, len(q) - 1)] for q, p in zip(self.queues, self.ptr)]

    def override_recovery_actions(self, actions: torch.Tensor, joint_pos: torch.Tensor) -> torch.Tensor:
        """Hold arm & open gripper during brief empty-grasp recovery windows."""
        if not any(self.reopen_left):
            return actions
        out = actions.clone()
        for e, left in enumerate(self.reopen_left):
            if left > 0:
                lift = self.reopen_lift.get(e) if hasattr(self, "reopen_lift") else None
                if lift is None:
                    out[e, :7] = joint_pos[e, :7]
                else:
                    # Opt-in (B): smoothstep from the trigger pose along a joint offset that lifts the hand.
                    start, dq = lift
                    u = (self.reopen_steps - left + 1) / self.reopen_steps
                    out[e, :7] = start + dq * (u * u * (3 - 2 * u))
                out[e, 7] = 1.0
        return out

    def set_reopen_lift(self, e: int, start: torch.Tensor, dq: torch.Tensor) -> None:
        """Opt-in (B): during env ``e``'s current reopen window, move ``start -> start + dq`` instead of holding."""
        if not hasattr(self, "reopen_lift"):
            self.reopen_lift = {}
        self.reopen_lift[e] = (start, dq)

    def clear_reopen_lift(self, e: int) -> None:
        if hasattr(self, "reopen_lift"):
            self.reopen_lift.pop(e, None)

    @torch.inference_mode()
    def step(
        self,
        front_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        state: torch.Tensor,
        done_mask: torch.Tensor,
    ) -> tuple[list[str], list[int]]:
        """Update subtask progress, stage monitor, and empty-grasp recovery; return (active_instructions, reset_envs)."""
        active = self.active_instructions()
        subtask_ids = torch.tensor([INSTR_TO_ID[t] for t in active], dtype=torch.long, device=self.device)
        done_logits, stage_logits = self.done_head(
            front_rgb.to(self.device),
            wrist_rgb.to(self.device),
            state.to(self.device),
            subtask_ids,
            return_stage=True,
        )
        probs = torch.sigmoid(done_logits).cpu().tolist()
        stages = stage_logits.argmax(dim=-1).cpu().tolist()
        grip_widths = (
            state[:, 7:9].mean(dim=-1).cpu().tolist()
            if state.shape[-1] >= 9
            else [1.0] * len(probs)
        )

        reset_envs: list[int] = []
        for e, (p, st, grip) in enumerate(zip(probs, stages, grip_widths)):
            if bool(done_mask[e]):
                continue
            self.steps_in_subtask[e] += 1
            if st == self.last_stage[e]:
                self.stage_stall_steps[e] += 1
            else:
                self.last_stage[e] = st
                self.stage_stall_steps[e] = 0

            # Track active open-gripper recovery countdown
            if self.reopen_left[e] > 0:
                self.reopen_left[e] -= 1
                self.empty_grip_streak[e] = 0
                if self.reopen_left[e] == 0:
                    reset_envs.append(e)
                continue

            # Detect closed empty gripper stall (<1.0 mm vs >=1.72 mm for any held object)
            if grip < self.empty_grip_threshold:
                self.empty_grip_streak[e] += 1
            else:
                self.empty_grip_streak[e] = 0

            if self.empty_grip_streak[e] >= self.empty_grip_stall_steps:
                self.reopen_left[e] = self.reopen_steps
                self.empty_grip_streak[e] = 0
                self.done_window[e].clear()
                self.done_streak[e] = 0
                continue

            has_next = self.ptr[e] + 1 < len(self.queues[e])
            if not has_next and self.retry_skipped and self.skipped[e] and self.retry_passes[e] < self.max_retry_passes:
                has_next = True
            if not has_next:
                continue

            # Require strictly stage == 3 (placing/retreating) with sliding-window hysteresis
            hit = int(self.steps_in_subtask[e] >= self.min_subtask_steps and p >= self.prob_threshold and st == 3)
            self.done_window[e].append(hit)
            self.done_streak[e] = sum(self.done_window[e])

            if self.done_streak[e] >= self.window_hits or self.steps_in_subtask[e] >= self.max_subtask_steps:
                if self.retry_skipped:
                    if self.done_streak[e] < self.window_hits:
                        self.skipped[e].append(self.queues[e][self.ptr[e]])
                    if self.ptr[e] + 1 >= len(self.queues[e]):
                        self.queues[e].extend(self.skipped[e])
                        self.skipped[e] = []
                        self.retry_passes[e] += 1
                self.ptr[e] += 1
                self.steps_in_subtask[e] = 0
                self.done_streak[e] = 0
                self.done_window[e].clear()
                self.empty_grip_streak[e] = 0
                self.last_stage[e] = 0
                self.stage_stall_steps[e] = 0
                if grip < self.empty_grip_threshold:
                    self.reopen_left[e] = self.reopen_steps
                reset_envs.append(e)
        return self.active_instructions(), reset_envs
