"""Real-Time Chunking (RTC) guided inpainting processor for Pi0.5 flow matching.

Implements Physical Intelligence's RTC guidance (arXiv:2506.07339) with two critical fixes
over stock LeRobot 0.4.4's `RTCProcessor`:
  1. Sets `x_t.requires_grad_(True)` BEFORE calling `denoise_step(x_t)` inside
     `torch.enable_grad()`, so the true VJP flows through the denoiser Jacobian
     instead of collapsing to an unguided linear blend.
  2. Applies prefix guidance weights strictly to the active arm joint dimensions
     (`:guide_dims`, default 7), leaving the gripper channel (dim 7) and padded
     action dims (8..31) unguided so open/close transitions are never suppressed.
"""

from __future__ import annotations

import math
import torch
from torch import Tensor


class GuidedRTCProcessor:
    """Drop-in replacement for LeRobot's `RTCProcessor` on `PI05Policy.model`."""

    def __init__(
        self,
        *,
        execution_horizon: int = 8,
        max_guidance_weight: float = 5.0,
        schedule: str = "exp",
        guide_dims: int = 7,
    ) -> None:
        if max_guidance_weight <= 0.0:
            raise ValueError(f"max_guidance_weight must be positive, got {max_guidance_weight}")
        if execution_horizon < 1:
            raise ValueError(f"execution_horizon must be >= 1, got {execution_horizon}")
        if schedule not in ("exp", "linear"):
            raise ValueError(f"unsupported RTC schedule: {schedule}")
        self.execution_horizon = int(execution_horizon)
        self.max_guidance_weight = float(max_guidance_weight)
        self.schedule = str(schedule)
        self.guide_dims = int(guide_dims)

    def is_debug_enabled(self) -> bool:
        return False

    def track(self, *args, **kwargs) -> None:
        return None

    def get_prefix_weights(self, start: int, end: int, total: int) -> Tensor:
        """Build 1D temporal prefix weights of length `total` in [0, 1].

        - Indices `[0, start)`: hard prefix weight = 1.0 (inference delay steps).
        - Indices `[start, end)`: soft decaying weight from 1 -> 0 (`exp` or `linear`).
        - Indices `[end, total)`: weight = 0.0 (free future planning).
        """
        start = max(0, min(int(start), int(total)))
        end = max(start, min(int(end), int(total)))
        weights = torch.zeros(total, dtype=torch.float32)
        if start > 0:
            weights[:start] = 1.0
        span = end - start
        if span > 0:
            lin = torch.linspace(1.0, 0.0, span + 2, dtype=torch.float32)[1:-1]
            if self.schedule == "exp":
                lin = lin * torch.expm1(lin).div(math.e - 1.0)
            weights[start:end] = lin
        return weights

    def denoise_step(
        self,
        x_t: Tensor,
        prev_chunk_left_over: Tensor | None,
        inference_delay: int | None,
        time: float | Tensor,
        original_denoise_step_partial,
        execution_horizon: int | None = None,
    ) -> Tensor:
        """Compute RTC-guided flow velocity at normalized flow time `time` in (0, 1]."""
        if prev_chunk_left_over is None or prev_chunk_left_over.shape[-2] == 0:
            return original_denoise_step_partial(x_t)

        delay = 0 if inference_delay is None else int(inference_delay)
        horizon = self.execution_horizon if execution_horizon is None else int(execution_horizon)

        x_in = x_t.detach().clone()
        squeezed = x_in.ndim < 3
        if squeezed:
            x_in = x_in.unsqueeze(0)

        prev = prev_chunk_left_over.detach().to(device=x_in.device, dtype=x_in.dtype)
        if prev.ndim < 3:
            prev = prev.unsqueeze(0)

        bsz, chunk_len, act_dim = x_in.shape
        avail = min(prev.shape[1], chunk_len)
        eff_horizon = min(horizon, avail)
        if eff_horizon <= 0:
            return original_denoise_step_partial(x_t)

        target = torch.zeros((bsz, chunk_len, act_dim), device=x_in.device, dtype=x_in.dtype)
        copy_dims = min(prev.shape[2], act_dim)
        target[:, :avail, :copy_dims] = prev[:, :avail, :copy_dims]

        t_weights = self.get_prefix_weights(delay, eff_horizon, chunk_len).to(
            device=x_in.device, dtype=x_in.dtype
        )
        d_mask = torch.zeros(act_dim, device=x_in.device, dtype=x_in.dtype)
        d_mask[: min(self.guide_dims, copy_dims)] = 1.0
        weights = t_weights.view(1, chunk_len, 1) * d_mask.view(1, 1, act_dim)

        t_val = float(time.item()) if isinstance(time, Tensor) else float(time)
        tau = 1.0 - t_val

        with torch.enable_grad():
            x_in.requires_grad_(True)
            v_t = original_denoise_step_partial(x_in)
            x1_t = x_in - t_val * v_t
            err = (target - x1_t) * weights
            grad_outputs = err.detach()
            correction = torch.autograd.grad(
                outputs=x1_t,
                inputs=x_in,
                grad_outputs=grad_outputs,
                retain_graph=False,
                create_graph=False,
            )[0]

        # Schedule-safe guidance scale clamped by max_guidance_weight (Pi0.5 convention: t: 1 -> 0)
        if tau <= 1e-6:
            g_w = self.max_guidance_weight
        else:
            one_m_tau = max(1e-6, 1.0 - tau)
            inv_r2 = (one_m_tau * one_m_tau + tau * tau) / (one_m_tau * one_m_tau)
            c = one_m_tau / tau
            g_w = min(self.max_guidance_weight, c * inv_r2)

        result = (v_t.detach() - g_w * correction.detach() * d_mask.view(1, 1, act_dim)).to(dtype=x_t.dtype)
        if squeezed:
            result = result.squeeze(0)
        return result
