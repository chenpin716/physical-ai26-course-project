"""V1 front-only soft evidence gate. The underlying RGB overlay stays unchanged."""

import math
from types import MethodType
from pathlib import Path
from foreground import foreground
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

SIDE = "front_focus.safetensors"
VIEWS = ("observation.images.front", "observation.images.wrist")


class FrontFocus(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.project = nn.Linear(dim, 128)
        self.query = nn.Linear(dim, 128)
        self.score = nn.Linear(128, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.constant_(self.score.bias, 1.5)

    def forward(self, tokens, front, language, text_mask, visible, alpha=None):
        # Use the cyan object or pink landing target to protect the contact patch and its neighbors.
        n = math.isqrt(tokens.shape[1])
        if n * n != tokens.shape[1] or front.shape[1] != 3:
            raise ValueError("unexpected visual patch layout")
        r, g, b = front.unbind(1)
        cyan = (torch.minimum(g, b) - r > 0.75) & (torch.minimum(g, b) > 0.2)
        pink = (r > 0.55) & (b > 0.25) & (g < -0.2)
        cue = cyan | pink
        target = F.adaptive_max_pool2d(cue[:, None].float(), (n, n))
        keep = F.max_pool2d(target, 3, 1, 1).flatten(1).bool()
        if alpha is not None:
            # Keep dense arm/object patches and letterboxing intact.
            protected = F.adaptive_avg_pool2d(alpha, (n, n)).flatten(1) > 0.22
            keep = keep | protected
        eligible = (
            visible[:, None].bool()
            & target.flatten(1).bool().any(1, keepdim=True)
            & ~keep
        )
        text = text_mask.float().unsqueeze(-1)
        query = (language.float() * text).sum(1) / text.sum(1).clamp_min(1)
        vision = self.norm(tokens.float())
        region = target.flatten(2)
        local = (region @ vision).squeeze(1) / region.sum(-1).clamp_min(1)
        feat = self.project(vision) + self.query(self.norm(query) + local)[:, None]
        strength = torch.sigmoid(self.score(F.silu(feat)).squeeze(-1).float())
        gate = torch.where(eligible, 0.75 + 0.25 * strength, 1.0)
        # Attenuate local contrast without pruning tokens or shifting position IDs.
        delta = tokens.float().mean(1, keepdim=True) - tokens.float()
        out = tokens + ((1 - gate[..., None]) * delta).to(tokens.dtype)
        avg = ((strength - 0.65) * eligible).sum(-1) / eligible.sum(-1).clamp_min(1)
        return out, 0.02 * avg.square().mean(), gate


def attach(policy, path=None):
    if tuple(policy.config.image_features) != VIEWS:
        raise ValueError("V1 front and wrist order required")
    model = policy.model
    if hasattr(model, "front_focus"):
        raise ValueError("already attached")
    embed = model.paligemma_with_expert.paligemma.language_model.embed_tokens
    module = FrontFocus(embed.embedding_dim)
    if path is not None:
        module.load_state_dict(load_file(str(Path(path) / SIDE)), strict=True)
        module.requires_grad_(False).eval()
    model.front_focus = module.to(device=embed.weight.device)
    original = model.embed_prefix

    def prefix(self, images, img_masks, tokens, masks):
        if len(images) != 2 or len(img_masks) != 2:
            raise ValueError("both views required")
        view, alpha = foreground(images[0])
        embs, pad, att = original([view, images[1]], img_masks, tokens, masks)
        width = (embs.shape[1] - tokens.shape[1]) // 2
        front, penalty, gate = self.front_focus(
            embs[:, :width],
            images[0],
            embs[:, -tokens.shape[1] :],
            masks,
            img_masks[0] & img_masks[1],
            alpha,
        )
        self.focus_penalty = penalty
        self.focus_weights = gate.detach()
        return torch.cat([front, embs[:, width:]], dim=1), pad, att

    model.embed_prefix = MethodType(prefix, model)
    return module


def save_split(policy, folder, save_base):
    # LeRobot loads Pi0.5 strictly before attaching the extra module.
    module = policy.model.front_focus
    del policy.model.front_focus
    try:
        result = save_base()
        save_file(module.state_dict(), str(Path(folder) / SIDE))
        return result
    finally:
        policy.model.front_focus = module
