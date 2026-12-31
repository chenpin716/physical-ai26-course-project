#!/usr/bin/env python3
"""Drop-in wrapper around `lerobot-train` adding EMA weight averaging and critical-phase loss weighting.

Usage (identical to `lerobot-train`, plus optimization flags):
  python scripts/train_pi05_optimized.py \
    --ema_decay=0.999 --ema_warmup_steps=500 --ema_device=cuda \
    --phase_weight_phases=1,5 --phase_weight_value=2.0 \
    --dataset.repo_id=... --policy.type=pi05 ...
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import MethodType

import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

REPO_ROOT = Path(os.environ.get("PHYSICALAI_REPO_ROOT", str(Path(__file__).resolve().parents[2])))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class ModelEMA:
    """Exponential moving average of trainable weights, kept in fp32.

    bf16 weights cannot hold a 0.1% step (8-bit mantissa), so the shadow is fp32; updates use fused
    ``torch._foreach`` kernels over cached (param, shadow) pairs instead of a Python loop per tensor.
    Weights are swapped in place (``copy_``), so a ``torch.compile``d forward keeps working.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        decay: float = 0.999,
        warmup_steps: int = 500,
        device: str = "cuda",
    ) -> None:
        self.decay = float(decay)
        self.warmup_steps = int(warmup_steps)
        self.device = torch.device(device)
        self.num_updates = 0
        self.names = [n for n, p in model.named_parameters() if p.requires_grad]
        params = dict(model.named_parameters())
        self.shadow: dict[str, torch.Tensor] = {
            n: params[n].detach().to(device=self.device, dtype=torch.float32).clone() for n in self.names
        }
        self._backup: dict[str, torch.Tensor] = {}

    def _pairs(self, model: torch.nn.Module):
        params = dict(model.named_parameters())
        return [params[n] for n in self.names], [self.shadow[n] for n in self.names]

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.num_updates += 1
        params, shadows = self._pairs(model)
        src = [p.detach().to(device=self.device, dtype=torch.float32) for p in params]
        if self.num_updates <= self.warmup_steps:
            # Track raw weights directly during warmup so EMA does not lag behind the initial ramp.
            torch._foreach_copy_(shadows, src)
            return
        eff_step = self.num_updates - self.warmup_steps
        d = min(self.decay, (1.0 + eff_step) / (10.0 + eff_step))
        torch._foreach_lerp_(shadows, src, 1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: torch.nn.Module) -> None:
        """Swap EMA weights into `model`, backing up raw training weights."""
        params, shadows = self._pairs(model)
        self._backup = {n: p.detach().clone() for n, p in zip(self.names, params)}
        for p, s in zip(params, shadows):
            p.copy_(s.to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def restore(self, model: torch.nn.Module) -> None:
        """Restore raw training weights after saving an EMA checkpoint."""
        params, _ = self._pairs(model)
        for n, p in zip(self.names, params):
            if n in self._backup:
                p.copy_(self._backup[n])
        self._backup = {}


def compute_phase_weighted_loss(
    per_sample_loss: torch.Tensor,
    phases: torch.Tensor,
    target_phases: tuple[int, ...],
    weight_value: float,
    levels: torch.Tensor | None = None,
    high_stack_weight: float = 1.0,
    recovery: torch.Tensor | None = None,
    recovery_weight: float = 1.0,
    advantage: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply mean-normalized per-sample weights to critical contact phases (e.g., Phase 1 & 5).

    `levels` counts the bowls already under the one being stacked; third and fourth bowls get
    `high_stack_weight` on top of the phase weight. `recovery` marks post-deviation corrective
    frames (`recovery_weight`), and `advantage` optionally scales samples by RECAP weights.
    """
    p = phases
    while p.ndim > 1:
        p = p[:, 0]
    p = p.to(device=per_sample_loss.device).long()
    mask = torch.zeros_like(p, dtype=torch.bool)
    for tp in target_phases:
        mask |= p == tp
    weights = torch.where(mask, per_sample_loss.new_full(per_sample_loss.shape, weight_value), 1.0)
    if levels is not None:
        high = levels.reshape(levels.shape[0], -1)[:, 0].to(weights.device) >= 2
        weights = torch.where(high, weights * high_stack_weight, weights)
    if recovery is not None and recovery_weight != 1.0:
        rec = recovery.reshape(recovery.shape[0], -1)[:, 0].to(weights.device) > 0
        weights = torch.where(rec, weights * recovery_weight, weights)
    if advantage is not None:
        adv = advantage.reshape(advantage.shape[0], -1)[:, 0].to(device=weights.device, dtype=weights.dtype)
        weights = weights * adv.clamp_min(0.0)
    weights = weights / weights.mean().clamp_min(1e-6)
    return (per_sample_loss * weights).mean()


def keep_subtask_columns() -> None:
    """LeRobot 0.4.4 drops unknown batch keys, so `subtask.*` never reached the loss."""
    from lerobot.processor import converters

    original = converters._extract_complementary_data
    if getattr(original, "keeps_subtask", False):
        return

    def extract(batch):
        return {**original(batch), **{k: v for k, v in batch.items() if k.startswith("subtask.")}}

    extract.keeps_subtask = True
    converters._extract_complementary_data = extract


class ScoredFrames(torch.utils.data.Sampler):
    """Shuffled frames that have at least one scored action. Every process draws the same order."""

    def __init__(self, valid, seed: int = 0):
        self.indices = torch.nonzero(torch.as_tensor(valid).reshape(-1) > 0).reshape(-1)
        self.seed, self.epoch = seed, 0

    def __len__(self) -> int:
        return len(self.indices)

    def __iter__(self):
        order = torch.randperm(len(self.indices), generator=torch.Generator().manual_seed(self.seed + self.epoch))
        self.epoch += 1
        return iter(self.indices[order].tolist())


def sample_scored_frames(lerobot_train, seed: int = 0) -> None:
    """Do not spend GPU time on frames whose loss is fully masked (deliberate offsets)."""
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    make_dataset, seen = lerobot_train.make_dataset, {}

    def keep(*args, **kwargs):
        seen["dataset"] = make_dataset(*args, **kwargs)
        return seen["dataset"]

    def sampler(*_, **__):
        valid = seen["dataset"].hf_dataset.with_format("numpy")["subtask.valid"][:]
        out = ScoredFrames(valid, seed)
        print(f"[OptTrain] Sampling {len(out)} scored frames of {len(valid)}", flush=True)
        return out

    lerobot_train.make_dataset = keep
    lerobot_train.EpisodeAwareSampler = sampler
    PI05Config.drop_n_last_frames = 0  # makes lerobot_train ask for a sampler


def valid_action_loss(losses: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-sample loss over correct actions only. `losses` is (B, T, D), `valid` counts steps."""
    v = valid.reshape(valid.shape[0], -1)[:, 0].to(losses.device)
    mask = (torch.arange(losses.shape[1], device=losses.device)[None] < v[:, None]).to(losses.dtype)
    # Normalize over the batch so short chunks are not up-weighted.
    return (losses.mean(dim=2) * mask).mean(dim=1) / mask.mean().clamp_min(1e-6)


# Same layers LeRobot keeps in fp32 when it loads a bf16 policy.
KEEP_FP32 = (
    "vision_tower.vision_model.embeddings.patch_embedding.weight",
    "vision_tower.vision_model.embeddings.patch_embedding.bias",
    "vision_tower.vision_model.embeddings.position_embedding.weight",
    "input_layernorm",
    "post_attention_layernorm",
    "model.norm",
)


def to_inference_precision(folder: Path) -> None:
    """Store an fp32-trained checkpoint as bf16 so the simulator GPU can load it. Rounds once, at the end."""
    import json

    from safetensors.torch import load_file, save_file

    path = Path(folder) / "model.safetensors"
    heads = ("action_in_proj", "action_out_proj", "time_mlp")
    tensors = {
        k: v.to(torch.bfloat16)
        if v.dtype == torch.float32 and not any(n in k for n in KEEP_FP32 + heads)
        else v
        for k, v in load_file(path).items()
    }
    part = path.with_suffix(".part")
    save_file(tensors, part, metadata={"format": "pt"})
    part.replace(path)
    config = Path(folder) / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "dtype": "bfloat16"}, indent=4))


def enable_speedups() -> None:
    """Fused AdamW, and gradients that share memory with the DDP buffers."""
    from functools import partial

    import accelerate.utils

    torch.optim.AdamW = partial(torch.optim.AdamW, fused=True)
    accelerate.utils.DistributedDataParallelKwargs = partial(
        accelerate.utils.DistributedDataParallelKwargs, gradient_as_bucket_view=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ema_decay", type=float, default=0.999, help="EMA decay (<=0 disables EMA).")
    parser.add_argument("--ema_warmup_steps", type=int, default=500, help="Steps before EMA averaging starts.")
    parser.add_argument("--ema_device", type=str, default="cuda", choices=("cuda", "cpu"))
    parser.add_argument(
        "--phase_weight_phases",
        type=str,
        default="1,5",
        help="Comma-separated `subtask.phase` IDs to upweight (default: 1,5 = grasp descent & basket placement).",
    )
    parser.add_argument(
        "--phase_weight_value",
        type=float,
        default=2.0,
        help="Loss multiplier for target phases (1.0 disables phase weighting).",
    )
    parser.add_argument("--high_stack_weight", type=float, default=1.0, help="Extra multiplier for stacking a third or fourth bowl (needs `subtask.level`).")
    parser.add_argument("--recovery_weight", type=float, default=1.0, help="Extra multiplier for post-deviation corrective recovery frames (needs `subtask.recovery`).")
    parser.add_argument(
        "--see_less_budget",
        type=float,
        default=0.0,
        help="Optional See Less Visual Evidence Budget in (0, 1] (0.0 disables See Less; e.g. 0.55).",
    )
    parser.add_argument("--speedups", action="store_true", help="Fused AdamW and shared DDP gradient memory.")
    parser.add_argument("--scored_only", action="store_true", help="Sample only frames that count in the loss.")
    parser.add_argument("--save_bf16", action="store_true", help="Convert saved checkpoints to bf16 for inference.")
    parser.add_argument("--see_less_hidden_dim", type=int, default=256)
    parser.add_argument("--see_less_loss_weight", type=float, default=0.02)
    opt_args, remaining = parser.parse_known_args()
    target_phases = tuple(int(x.strip()) for x in opt_args.phase_weight_phases.split(",") if x.strip())

    import lerobot.policies.factory as policy_factory
    from lerobot.scripts import lerobot_train

    orig_make_policy = policy_factory.make_policy
    orig_update_policy = lerobot_train.update_policy
    keep_subtask_columns()
    if opt_args.speedups:
        enable_speedups()
    if opt_args.scored_only:
        sample_scored_frames(lerobot_train)
    ema_holder: dict[str, ModelEMA | None] = {"ema": None, "policy": None}

    def _patched_make_policy(*args, **kwargs):
        policy = orig_make_policy(*args, **kwargs)
        ema_holder["policy"] = policy

        use_see_less = opt_args.see_less_budget > 0.0
        if use_see_less:
            from scripts.see_less.visual_evidence_budget import attach_see_less, save_see_less

            attach_see_less(
                policy,
                budget=opt_args.see_less_budget,
                hidden_dim=opt_args.see_less_hidden_dim,
                budget_loss_weight=opt_args.see_less_loss_weight,
            )
            print(
                f"[OptTrain] Attached See Less VisualEvidenceBudgetModule "
                f"(budget={opt_args.see_less_budget}, hidden_dim={opt_args.see_less_hidden_dim}, "
                f"loss_weight={opt_args.see_less_loss_weight})",
                flush=True,
            )

        use_phase_w = opt_args.phase_weight_value != 1.0 and bool(target_phases)
        if use_phase_w or use_see_less:
            orig_forward = policy.forward
            model_forward = policy.model.forward
            action_dim = policy.config.output_features["action"].shape[0]
            seen = {}

            def _keep_losses(*args, **kwargs):
                seen["losses"] = model_forward(*args, **kwargs)
                return seen["losses"]

            policy.model.forward = _keep_losses

            def _opt_forward(self, batch, reduction="mean"):
                if use_phase_w and reduction == "mean":
                    if "subtask.phase" not in batch:
                        raise KeyError("subtask.phase did not reach the loss; phase weighting would be silently off")
                    if opt_args.high_stack_weight != 1.0 and "subtask.level" not in batch:
                        raise KeyError("subtask.level did not reach the loss; high-stack weighting would be silently off")
                    if opt_args.recovery_weight != 1.0 and "subtask.recovery" not in batch:
                        raise KeyError("subtask.recovery did not reach the loss; recovery weighting would be silently off")
                    per_sample_loss, output_dict = orig_forward(batch, reduction="none")
                    losses = seen.pop("losses")
                    if "subtask.valid" in batch:
                        per_sample_loss = valid_action_loss(losses[:, :, :action_dim], batch["subtask.valid"])
                    loss = compute_phase_weighted_loss(
                        per_sample_loss,
                        batch["subtask.phase"],
                        target_phases,
                        opt_args.phase_weight_value,
                        batch["subtask.level"] if opt_args.high_stack_weight != 1.0 else None,
                        opt_args.high_stack_weight,
                        batch["subtask.recovery"] if opt_args.recovery_weight != 1.0 else None,
                        opt_args.recovery_weight,
                        batch.get("subtask.advantage"),
                    )
                else:
                    loss, output_dict = orig_forward(batch, reduction=reduction)
                if use_see_less:
                    b_loss = self.model.visual_evidence_budget.last_budget_loss
                    if b_loss is not None:
                        loss = loss + b_loss.to(dtype=loss.dtype)
                        output_dict["see_less_budget_loss"] = float(b_loss.detach().item())
                output_dict["loss"] = float(loss.detach().mean().item())
                return loss, output_dict

            policy.forward = MethodType(_opt_forward, policy)
            if use_phase_w:
                print(
                    f"[OptTrain] Enabled critical-phase loss weighting: phases={target_phases}, "
                    f"weight={opt_args.phase_weight_value}x (mean-normalized), "
                    f"high stacks {opt_args.high_stack_weight}x, recovery {opt_args.recovery_weight}x",
                    flush=True,
                )

        is_rank0 = int(os.environ.get("RANK", "0")) == 0
        ema = None
        if opt_args.ema_decay > 0.0 and is_rank0:
            ema = ModelEMA(
                policy,
                decay=opt_args.ema_decay,
                warmup_steps=opt_args.ema_warmup_steps,
                device=opt_args.ema_device,
            )
            ema_holder["ema"] = ema
            print(
                f"[OptTrain] Enabled ModelEMA (rank 0): decay={opt_args.ema_decay}, "
                f"warmup={opt_args.ema_warmup_steps}, device={opt_args.ema_device}",
                flush=True,
            )

        if ema is not None or use_see_less:
            orig_save = policy.save_pretrained

            def _save_opt_pretrained(self, save_directory, *s_args, **s_kwargs):
                applied_ema = ema is not None and ema.num_updates > 0
                if applied_ema:
                    ema.apply_to(self)
                try:
                    res = orig_save(save_directory, *s_args, **s_kwargs)
                    if use_see_less:
                        from scripts.see_less.visual_evidence_budget import save_see_less
                        save_see_less(
                            self.model.visual_evidence_budget,
                            Path(save_directory) / "visual_evidence_budget.pt",
                        )
                finally:
                    if applied_ema:
                        ema.restore(self)
                if opt_args.save_bf16:
                    to_inference_precision(save_directory)
                if applied_ema:
                    print(
                        f"[OptTrain] Saved EMA checkpoint (updates={ema.num_updates}) -> {save_directory}",
                        flush=True,
                    )
                return res

            policy.save_pretrained = MethodType(_save_opt_pretrained, policy)
        return policy

    def _patched_update_policy(*args, **kwargs):
        result = orig_update_policy(*args, **kwargs)
        ema = ema_holder["ema"]
        pol = ema_holder["policy"]
        if ema is not None and pol is not None:
            ema.update(pol)
            if ema.num_updates == 40:
                print(f"[OptTrain] peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        return result

    policy_factory.make_policy = _patched_make_policy
    lerobot_train.make_policy = _patched_make_policy
    lerobot_train.update_policy = _patched_update_policy

    sys.argv = [sys.argv[0], *remaining]
    lerobot_train.main()


if __name__ == "__main__":
    main()
