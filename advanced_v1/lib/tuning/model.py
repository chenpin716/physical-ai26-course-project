"""Strict upstream initialization and portable trainable-only LoRA checkpoints."""

from pathlib import Path
import json
import torch
from torch import nn
from safetensors.torch import load_file, save_file
from hybrid.learning import verify_base, attach_focus
from hybrid.records import sha
from .data import config, save_processors, restore_processors
from .cues import VERSION

UPSTREAM = dict(
    kind="original-pi05",
    authorized=True,
    repo="lerobot/pi05_base",
    revision="22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0",
    sha256={
        "config.json": "367869712a2847c27e95c431ecb03f17bec4eee01a63995e2fb2d91940752b53",
        "model.safetensors": "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f",
    },
)
TIED = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
HEAD = "paligemma_with_expert.paligemma.lm_head.weight"
RANK = 16


class LoRA(nn.Module):
    def __init__(self, base, rank=RANK):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        out = self.base(x)
        return out + self.up(self.down(x.float())).to(out.dtype)


def build(base):
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    verify_base(base, UPSTREAM)
    cfg = config()
    cfg.pretrained_path = Path(base)
    policy = PI05Policy(cfg)
    w = load_file(str(base / "model.safetensors"), device="cpu")
    params = policy.model.state_dict(keep_vars=True)
    if (
        len(w) != 812
        or set(params) - set(w) != {TIED}
        or set(w) - set(params)
        or params[TIED] is not params[HEAD]
    ):
        raise ValueError("unrecognized base or tied embeddings")
    w[TIED] = w[HEAD]
    policy.model.load_state_dict(w, strict=True)
    del w
    policy.requires_grad_(False)
    core = policy.model.paligemma_with_expert
    for model in (core.paligemma.language_model, core.gemma_expert.model):
        for layer in model.layers:
            for name in ("q_proj", "v_proj"):
                setattr(layer.self_attn, name, LoRA(getattr(layer.self_attn, name)))
    policy.model.action_in_proj.requires_grad_(True)
    policy.model.action_out_proj.requires_grad_(True)
    attach_focus(policy)
    return policy


def trainable(p):
    return {k: v for k, v in p.named_parameters() if v.requires_grad}


def check_adapter(weights):
    if not weights or not all(torch.isfinite(w).all() for w in weights.values()):
        raise ValueError("nonfinite adapter")
    for part in ("gemma_expert", "paligemma.model.language_model", "front_focus.score"):
        if not any(
            (part in k and ("up.weight" in k or "score.weight" in k))
            and bool(v.count_nonzero())
            for k, v in weights.items()
        ):
            raise ValueError(f"untrained {part}")


def save(p, samples, folder, step, metrics):
    folder.mkdir()
    save_processors(samples, folder)
    values = {k: v.detach().cpu().contiguous() for k, v in trainable(p).items()}
    check_adapter(values)
    file = folder / "adapter.safetensors"
    save_file(values, str(file))
    data = dict(
        base=UPSTREAM,
        step=step,
        metrics=metrics,
        rank=RANK,
        version=VERSION,
        adapter_sha=sha(file),
        recipe_sha=sha(folder / "recipe.json"),
    )
    with (folder / "checkpoint.json").open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def load_adapter(policy, folder):
    info = json.loads((folder / "checkpoint.json").read_text())
    file = folder / "adapter.safetensors"
    if (
        info["base"] != UPSTREAM
        or info["rank"] != RANK
        or info["version"] != VERSION
        or sha(file) != info["adapter_sha"]
        or sha(folder / "recipe.json") != info["recipe_sha"]
    ):
        raise ValueError("mismatched checkpoint")
    weights = load_file(str(file))
    check_adapter(weights)
    params = trainable(policy)
    if set(weights) != set(params):
        raise ValueError("missing adapter keys")
    with torch.no_grad():
        for k, v in params.items():
            if v.shape != weights[k].shape or v.dtype != weights[k].dtype:
                raise ValueError(k)
            v.copy_(weights[k])
    return restore_processors(folder)


def deploy(base, folder, device):
    policy = build(base)
    pre, post = load_adapter(policy, folder)
    policy.config.gradient_checkpointing = False
    policy.model.gradient_checkpointing_disable()
    policy.config.device = str(device)
    return policy.to(device).requires_grad_(False).eval(), pre, post
