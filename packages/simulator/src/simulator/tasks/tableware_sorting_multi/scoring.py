"""V2 scoring: every active instance rests in its category's basket; bowls form one nested stack.

Pure torch on physical quantities, so the FSM, rollouts and unit tests share one definition.
Instances of a category are interchangeable: there are no per-instance slots.
"""

import torch

from .layout import BASKET_FLOOR_Z, BASKET_POSITIONS, BASKET_SIZE, BOWL_STACK_STEP, CATEGORIES, CATEGORY_TO_BASKET

BASKETS = tuple(BASKET_POSITIONS)
_WALL = 0.008
_INNER_HALF = ((BASKET_SIZE[0] - 2 * _WALL) / 2, (BASKET_SIZE[1] - 2 * _WALL) / 2)


def score(centre_xy, bottom, up, speed, active, category_ids, details=False):
    """Return (success, partial, wrong_basket).

    centre_xy: (E, N, 2) env-local footprint centres; bottom: (E, N) env-local bottom z; up: (E, N) z of the
    body z-axis; speed: (E, N) m/s; active: (E, N) bool; category_ids: (N,) index into CATEGORIES.
    """
    basket_xy = centre_xy.new_tensor([BASKET_POSITIONS[b] for b in BASKETS])
    inner = centre_xy.new_tensor(_INNER_HALF)
    inside_xy = ((centre_xy[:, :, None, :] - basket_xy).abs() < inner - 0.006).all(dim=-1)  # (E, N, B)
    bowls = category_ids == CATEGORIES.index("bowls")
    # Bowls may sit up to three nesting steps above the floor; everything else rests on the floor.
    max_lift = torch.where(bowls, 3 * BOWL_STACK_STEP + 0.015, 0.022)
    lift = bottom - BASKET_FLOOR_Z
    in_height = (lift >= -0.008) & (lift <= max_lift)
    inside = inside_xy & in_height[..., None]
    own = centre_xy.new_tensor(
        [BASKETS.index(CATEGORY_TO_BASKET[CATEGORIES[c]]) for c in category_ids.tolist()], dtype=torch.long,
    )
    in_own = inside.gather(-1, own[None, :, None].expand(*inside.shape[:2], 1)).squeeze(-1)
    # Piled cutlery (user-approved) leans on its neighbours, so only bowls and cups must stay upright.
    cutlery = category_ids == CATEGORIES.index("cutlery")
    # Nested bowls 2-4 deep vibrate in PhysX (0.03-0.2 m/s instantaneous, < 4 mm drift over 5 s, unchanged with
    # 32 solver iterations): judge them by the nesting geometry below instead of the instantaneous speed.
    speed_limit = torch.where(bowls, 0.25, 0.05)
    stable = (speed < speed_limit) & ((up > 0.92) | cutlery)
    placed = in_own & stable & active
    other = inside & (torch.arange(len(BASKETS), device=own.device) != own[:, None])[None]
    wrong = (other.any(dim=-1) & active).sum(dim=1)

    # Bowls in the green basket must form one stack: sorted bottoms step by BOWL_STACK_STEP from the floor.
    big = torch.finfo(bottom.dtype).max
    bowl_bottom = torch.where(bowls[None] & placed, lift, big)
    ordered = bowl_bottom.sort(dim=1).values
    n_bowls = (bowls[None] & active).sum(dim=1)
    k = torch.arange(bottom.shape[1], device=bottom.device)
    expected = k[None].to(bottom.dtype) * BOWL_STACK_STEP
    nested = ((ordered - expected).abs() < 0.015) | (k[None] >= n_bowls[:, None])
    nested = nested.all(dim=1)

    total = active.sum(dim=1)
    matched = placed.sum(dim=1)
    success = (matched == total) & (total > 0) & (wrong == 0) & nested
    if details:
        return success, matched / total.clamp_min(1), wrong, {
            "in_own": in_own, "in_height": in_height, "stable": stable, "placed": placed, "nested": nested,
        }
    return success, matched / total.clamp_min(1), wrong
