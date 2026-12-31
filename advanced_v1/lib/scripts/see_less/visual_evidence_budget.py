"""See Less (Visual Evidence Budgets, arXiv:2606.02735) plug-in module for Pi0.5.

Attaches a lightweight language-conditioned Visual Evidence Scorer to PI05Policy's
`embed_prefix` so that only the top-K (`budget * N_patches`) most task-relevant visual
tokens per camera are exposed to PaliGemma + Action Expert via `pad_masks`, with
Straight-Through Estimator (STE) gradients flowing directly from the flow-matching loss
(zero manual mask/bbox annotations required).
"""

from __future__ import annotations

import math
from pathlib import Path
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F


class VisualEvidenceBudgetModule(nn.Module):
    """Language-conditioned visual token evidence scorer with per-view budgets & hard-STE or soft-floor gating."""

    def __init__(
        self,
        embed_dim: int = 2048,
        hidden_dim: int = 256,
        budget: float = 0.50,
        view_budgets: tuple[float, ...] | list[float] | None = None,
        soft_floor: float = 0.0,
        temperature: float = 1.0,
        budget_loss_weight: float = 0.02,
    ) -> None:
        super().__init__()
        if not (0.0 < budget <= 1.0):
            raise ValueError(f"budget must be in (0, 1], got {budget}")
        if not (0.0 <= soft_floor < 1.0):
            raise ValueError(f"soft_floor must be in [0, 1), got {soft_floor}")
        if view_budgets is not None:
            view_budgets = tuple(float(b) for b in view_budgets)
            if not view_budgets or any(not (0.0 < b <= 1.0) for b in view_budgets):
                raise ValueError(f"view_budgets must be non-empty values in (0, 1], got {view_budgets}")
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.budget = float(budget)
        self.view_budgets = view_budgets
        self.soft_floor = float(soft_floor)
        self.temperature = float(temperature)
        self.budget_loss_weight = float(budget_loss_weight)

        self.vis_norm = nn.LayerNorm(embed_dim)
        self.lang_norm = nn.LayerNorm(embed_dim)
        self.vis_proj = nn.Linear(embed_dim, hidden_dim)
        self.lang_proj = nn.Linear(embed_dim, hidden_dim)
        self.score_head = nn.Sequential(
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        # Keep initial scores near 0 so training starts smoothly without collapsing tokens
        nn.init.zeros_(self.score_head[-1].weight)
        nn.init.zeros_(self.score_head[-1].bias)

        # Latest diagnostics (populated on every forward pass for logging/visualization)
        self.last_budget_loss: torch.Tensor | None = None
        self.last_masks: list[torch.Tensor] = []
        self.last_scores: list[torch.Tensor] = []

    def budget_for_view(self, view_idx: int) -> float:
        if self.view_budgets is None:
            return self.budget
        return self.view_budgets[min(view_idx, len(self.view_budgets) - 1)]

    def score_tokens(self, img_emb: torch.Tensor, lang_query: torch.Tensor) -> torch.Tensor:
        """Compute per-patch evidence logits (B, N) conditioned on language query (B, D)."""
        w_dtype = self.vis_proj.weight.dtype
        v = self.vis_proj(self.vis_norm(img_emb.to(dtype=w_dtype)))  # (B, N, H)
        q = self.lang_proj(self.lang_norm(lang_query.to(dtype=w_dtype))).unsqueeze(1)  # (B, 1, H)
        fused = v * q / math.sqrt(self.hidden_dim)
        logits = self.score_head(fused).squeeze(-1)  # (B, N)
        # Residual cosine similarity gives a clean zero-shot prior at step 0
        cos = F.cosine_similarity(v.float(), q.float(), dim=-1)
        return logits.float() + 0.5 * cos

    def apply_budget(
        self,
        img_emb: torch.Tensor,
        img_mask: torch.Tensor,
        lang_query: torch.Tensor,
        *,
        view_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply per-view Visual Evidence Budget and return (gated_emb, token_pad_mask, budget_loss)."""
        bsize, num_tokens, _ = img_emb.shape
        target_budget = self.budget_for_view(view_idx)
        scores = self.score_tokens(img_emb, lang_query)  # (B, N)
        soft_gate = torch.sigmoid(scores / self.temperature)

        # Mild calibration loss keeps average soft gate aligned with the target per-view budget
        budget_loss = self.budget_loss_weight * (soft_gate.mean(dim=-1) - target_budget).square().mean()

        if self.soft_floor > 0.0:
            # Soft-floor gating: f + (1 - f) * m keeps all tokens attendable while attenuating clutter
            gate = self.soft_floor + (1.0 - self.soft_floor) * soft_gate
            gated_emb = img_emb * gate.unsqueeze(-1).to(dtype=img_emb.dtype)
            token_pad_mask = img_mask[:, None].expand(bsize, num_tokens)
            self.last_masks.append(gate.detach())
            self.last_scores.append(soft_gate.detach())
            return gated_emb, token_pad_mask, budget_loss

        # Hard top-K selection strictly enforces the Visual Evidence Budget
        k = max(1, min(num_tokens, int(round(num_tokens * target_budget))))
        topk_idx = torch.topk(scores, k=k, dim=-1, sorted=False).indices
        hard_mask = torch.zeros_like(scores)
        hard_mask.scatter_(1, topk_idx, 1.0)

        # Straight-Through Estimator: forward uses hard budget mask, backward flows through soft_gate
        ste_gate = hard_mask + (soft_gate - soft_gate.detach())
        gated_emb = img_emb * ste_gate.unsqueeze(-1).to(dtype=img_emb.dtype)

        # Mask out dropped visual tokens in pad_masks so PaliGemma/Action Expert cannot attend to them
        token_pad_mask = (hard_mask > 0.5) & img_mask[:, None].expand(bsize, num_tokens)

        self.last_masks.append(hard_mask.detach())
        self.last_scores.append(soft_gate.detach())
        return gated_emb, token_pad_mask, budget_loss


def attach_see_less(
    pi05_policy,
    budget: float = 0.50,
    view_budgets: tuple[float, ...] | list[float] | None = None,
    soft_floor: float = 0.0,
    hidden_dim: int = 256,
    temperature: float = 1.0,
    budget_loss_weight: float = 0.02,
) -> VisualEvidenceBudgetModule:
    """Attach VisualEvidenceBudgetModule onto a loaded LeRobot PI05Policy instance."""
    model = pi05_policy.model
    # Infer VLM hidden size from language embedding layer
    embed_dim = model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.embedding_dim
    ref_param = next(model.parameters())
    veb = VisualEvidenceBudgetModule(
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        budget=budget,
        view_budgets=view_budgets,
        soft_floor=soft_floor,
        temperature=temperature,
        budget_loss_weight=budget_loss_weight,
    ).to(device=ref_param.device, dtype=ref_param.dtype)
    model.visual_evidence_budget = veb

    def _embed_prefix_see_less(self, images, img_masks, tokens, masks):
        embs = []
        pad_masks = []
        att_masks = []

        # 1. Embed language tokens FIRST so visual evidence scoring is language-conditioned
        def lang_embed_func(toks):
            le = self.paligemma_with_expert.embed_language_tokens(toks)
            return le * math.sqrt(le.shape[-1])

        lang_emb = self._apply_checkpoint(lang_embed_func, tokens)
        mask_f = masks.to(dtype=lang_emb.dtype).unsqueeze(-1)
        lang_query = (lang_emb * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)

        # 2. Embed images and enforce Visual Evidence Budget per camera
        self.visual_evidence_budget.last_masks = []
        self.visual_evidence_budget.last_scores = []
        total_budget_loss = None

        for view_idx, (img, img_mask) in enumerate(zip(images, img_masks, strict=True)):
            def image_embed_func(im):
                return self.paligemma_with_expert.embed_image(im)

            img_emb = self._apply_checkpoint(image_embed_func, img)
            bsize, num_img_embs = img_emb.shape[:2]

            gated_emb, token_pad_mask, b_loss = self.visual_evidence_budget.apply_budget(
                img_emb, img_mask, lang_query, view_idx=view_idx
            )
            total_budget_loss = b_loss if total_budget_loss is None else (total_budget_loss + b_loss)

            embs.append(gated_emb)
            pad_masks.append(token_pad_mask)
            att_masks += [0] * num_img_embs

        self.visual_evidence_budget.last_budget_loss = total_budget_loss

        # 3. Append language tokens (kept 100% unpruned)
        embs.append(lang_emb)
        pad_masks.append(masks)
        att_masks += [0] * lang_emb.shape[1]

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :].expand(pad_masks.shape[0], len(att_masks))
        return embs, pad_masks, att_masks

    model.embed_prefix = MethodType(_embed_prefix_see_less, model)
    return veb


def save_see_less(veb: VisualEvidenceBudgetModule, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": veb.state_dict(),
            "embed_dim": veb.embed_dim,
            "hidden_dim": veb.hidden_dim,
            "budget": veb.budget,
            "view_budgets": veb.view_budgets,
            "soft_floor": veb.soft_floor,
            "temperature": veb.temperature,
            "budget_loss_weight": veb.budget_loss_weight,
        },
        path,
    )


def load_see_less(pi05_policy, path: str | Path) -> VisualEvidenceBudgetModule:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    veb = attach_see_less(
        pi05_policy,
        budget=ckpt["budget"],
        view_budgets=ckpt.get("view_budgets"),
        soft_floor=ckpt.get("soft_floor", 0.0),
        hidden_dim=ckpt["hidden_dim"],
        temperature=ckpt["temperature"],
        budget_loss_weight=ckpt["budget_loss_weight"],
    )
    veb.load_state_dict(ckpt["state_dict"])
    return veb
