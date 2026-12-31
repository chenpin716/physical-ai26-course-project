"""Object ontology, destination routing, and 10 fixed SADP commands for FoodCourt V2.

Staged roadmap:
- V2.0 (active): Independent tabletop bowls, cups, cutlery (`knife`, `fork`, `spoon`, reusable `chopstick`),
  recyclable trash (`drink_can`, `paper_box`, `plastic_cup`), and non-recyclable trash
  (`tissue`, `straw`, `disposable_chopstick`, `wrapper`) routed to 3 desktop baskets + 2 floor-standing bins.
- V2.1 (planned): Cutlery/trash resting inside bowls (`inside_uid`) -> clear before picking bowl.
- V2.2 (planned): Solid food waste in bowls -> `Empty the bowl.` into floor-standing `food_waste_bin`.
"""
from __future__ import annotations

BOWL_SUBTYPES = ("black", "gray")
CUP_SUBTYPES = ("orange", "white")
CUTLERY_SUBTYPES = ("knife", "fork", "spoon", "chopstick")
RECYCLABLE_SUBTYPES = ("drink_can", "paper_box", "plastic_cup")
NON_RECYCLABLE_SUBTYPES = ("tissue", "straw", "disposable_chopstick", "wrapper")
HAZARD_SUBTYPES = ("liquid_spill", "hot_soup", "broken_glass")

SUBTYPE_TO_CATEGORY: dict[str, str] = {
    **{s: "bowl" for s in BOWL_SUBTYPES},
    **{s: "cup" for s in CUP_SUBTYPES},
    **{s: "cutlery" for s in CUTLERY_SUBTYPES},
    **{s: "recyclable" for s in RECYCLABLE_SUBTYPES},
    **{s: "non_recyclable" for s in NON_RECYCLABLE_SUBTYPES},
    **{s: "hazard" for s in HAZARD_SUBTYPES},
}

CATEGORY_TO_BIN: dict[str, str] = {
    "bowl": "green_basket",
    "cup": "red_basket",
    "cutlery": "white_basket",
    "recyclable": "recycle_bin",
    "non_recyclable": "trash_bin",
    "hazard": "SAFE_STOP",
}

# Exact 5 V1 commands preserved verbatim + 5 V2.0 commands = 10 fixed SADP commands.
V1_COMMANDS: tuple[str, ...] = (
    "Pick the bowl.",
    "Place the bowl.",
    "Stack the bowl.",
    "Pick the cup.",
    "Place the cup.",
)

V2_EXTRA_COMMANDS: tuple[str, ...] = (
    "Pick the cutlery.",
    "Place the cutlery.",
    "Pick the trash.",
    "Recycle the trash.",
    "Discard the trash.",
)

ALL_V2_COMMANDS: tuple[str, ...] = V1_COMMANDS + V2_EXTRA_COMMANDS


def category_of(subtype: str) -> str:
    if subtype not in SUBTYPE_TO_CATEGORY:
        raise ValueError(f"Unknown FoodCourt V2 object subtype: {subtype!r}")
    return SUBTYPE_TO_CATEGORY[subtype]


def is_hazard(subtype: str) -> bool:
    return category_of(subtype) == "hazard"


def is_trash(subtype: str) -> bool:
    return category_of(subtype) in ("recyclable", "non_recyclable")


def destination_bin(subtype: str) -> str:
    return CATEGORY_TO_BIN[category_of(subtype)]


def pick_command(subtype: str) -> str:
    cat = category_of(subtype)
    if cat == "hazard":
        raise ValueError(f"Cannot issue Pick command for hazard subtype {subtype!r}")
    if cat in ("recyclable", "non_recyclable"):
        return "Pick the trash."
    return f"Pick the {cat}."


def destination_command(subtype: str, *, stack_level: int = 0) -> str:
    cat = category_of(subtype)
    if cat == "hazard":
        raise ValueError(f"Cannot issue destination command for hazard subtype {subtype!r}")
    if cat == "bowl":
        return "Stack the bowl." if stack_level > 0 else "Place the bowl."
    if cat == "cup":
        return "Place the cup."
    if cat == "cutlery":
        return "Place the cutlery."
    if cat == "recyclable":
        return "Recycle the trash."
    if cat == "non_recyclable":
        return "Discard the trash."
    raise ValueError(f"Unhandled category {cat!r}")
